#!/usr/bin/env bash
# Nightly citations pipeline: discover datasets, judge anchors, fetch and gate
# citations, score, embed and analyze, leaving the results in the working tree.
# scripts/publish_nightly.sh then commits them and opens the PR; it is a
# separate step so it gets a fresh App token (an App token lasts one hour, and
# this script can run longer).
#
# Runs from .github/workflows/nightly-pipeline.yml (#283), which checks out a
# fresh main and provides every credential through the environment:
#   GITHUB_TOKEN             - read-only GitHub access (the job's own token,
#                              which lasts the whole job)
#   CLAUDE_CODE_OAUTH_TOKEN  - the anchor judge's `claude -p` login
#   OPENALEX_API_KEY, SEMANTIC_SCHOLAR_API_KEY, PUBMED_API_KEY (optional)
# Nothing here depends on a host login, a keyring, or a GPU. It replaced the
# hallu cron, which went dark from 2026-11-20 when first its `claude` login
# expired and then its `gh` login moved into a keyring cron cannot read.
#
# The workflow's concurrency group stands in for the old flock, and the fresh
# checkout for the old `git reset --hard` (so the re-exec handover that guarded
# against a script resetting its own tree is gone with it).
set -uo pipefail

TS="${PIPELINE_TS:-$(date -u +%Y-%m-%dT%H-%M-%SZ)}"
# auto: cuda when present (a GPU runner), else mps, else cpu.
DEVICE="${PIPELINE_DEVICE:-auto}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

trap 'rc=$?; if [ $rc -ne 0 ]; then echo "FAILED rc=$rc at line $LINENO"; fi' EXIT

echo "=== nightly $TS start (host=$(hostname), device=$DEVICE) ==="
cd "$REPO_DIR"

# Without a token, retrieve-metadata falls back to the unauthenticated public
# API (60 req/hr) and stalls after a handful of repos.
if [ -z "${GITHUB_TOKEN:-}" ]; then
  echo "ERROR: GITHUB_TOKEN is empty; aborting" >&2
  exit 2
fi

echo "main at $(git rev-parse --short HEAD)"

DATASETS_LIST="$(mktemp "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/discovered.XXXXXX")"

# 1. Discover via catalog (api.nemar.org/datasets, no GitHub for this step).
echo "--- discover ---"
uv run dataset-citations-discover \
  --source catalog \
  --output-file "$DATASETS_LIST" \
  --no-catalog-cache || {
  echo "ERROR: dataset-citations-discover failed (catalog unreachable); aborting." >&2
  exit 2
}

# 2. Retrieve dataset metadata from GitHub (App token: 5,000 req/hr of its own).
# Moved ahead of `update` in phase 4 (#88) so anchor adjudication has dataset
# descriptions available, and the subsequent `update` step can consume the
# anchor-judgment sidecars produced below.
# `--skip-existing` keeps steady-state runs cheap and (more importantly) ducks
# the GitHub secondary rate limit that bit us during the post-#76 backfill:
# refetching ~3000 unchanged dataset_description.json + README files every
# weekly run is wasted quota. Trade-off: a dataset's GitHub-side description
# / README will only refresh when the cached file is deleted; #82 (follow-up)
# adds a `--max-age-days` flag mirroring `update.py` so the freshness window
# is configurable without an explicit wipe.
echo "--- retrieve-metadata ---"
# Guard: the script uses `set -uo pipefail` (no -e), so a non-zero exit from
# any step would otherwise let the script continue. Adding the same guard
# pattern that the downstream steps already use so a GitHub rate-limit or
# transient PyGithub failure aborts cleanly instead of feeding the next
# step a stale `datasets/` tree.
uv run dataset-citations-retrieve-metadata \
  --citations-dir citations/json_opencite \
  --output-dir datasets \
  --skip-existing \
  --max-failures 10 || {
  echo "ERROR: dataset-citations-retrieve-metadata failed; aborting." >&2
  exit 2
}

# 3. Pin the anchor judge (#241): Claude Sonnet 5.5 through the `claude` CLI,
# authenticated by CLAUDE_CODE_OAUTH_TOKEN (a `claude setup-token` token). It replaced the
# Ollama/Gemma judge, which silently errored on every anchor once the shared
# host lost its models. No separate preflight: the judge CLI runs one real
# judgment as its health check and exits 2 when the CLI is missing, logged
# out, or the model is unknown. Keep in sync with llm_client._DEFAULT_MODEL:
# the pipeline and the gate sweep only trust sidecars written by this model.
export ANCHOR_JUDGE_MODEL="${ANCHOR_JUDGE_MODEL:-claude-sonnet-5-5}"

# 3a. Anchor adjudication: classify each anchor DOI as data_paper / umbrella /
# methodology / related_work / irrelevant and write sidecars under
# citations/anchor_judgments/. `--skip-existing` keeps steady-state runs cheap:
# only datasets with a new or relabeled anchor, a transient error, or a
# judgment from another model or prompt version are re-judged, and within
# those only the anchors that need it; an anchor opencite cannot resolve is
# retried monthly. A judge or prompt switch re-judges every anchor once
# (on the order of a thousand calls).
# The cron uses `set -uo pipefail` (no -e), so a non-zero exit from the CLI
# does NOT halt the script by default; the explicit `|| { exit; }` guard
# below stops before `update` when the judge failed its health check, tripped
# its circuit breaker, a sidecar write failed, or the judge, opencite, or the
# anchor source failed on more than 10% of fresh calls. The anchor gate fails
# closed, so an unjudged anchor never contributes citations either way.
echo "--- judge-anchors (claude) ---"
#     --citations-dir makes --skip-existing coverage-aware (#180): a dataset
#     whose citation JSON records an anchor the sidecar has no judgment for is
#     re-judged rather than skipped. --datasets-dir judges against the dataset
#     description retrieve-metadata cached above, not a fresh GitHub fetch.
uv run dataset-citations-judge-anchors \
  --dataset-list-file "$DATASETS_LIST" \
  --output-dir citations/anchor_judgments \
  --citations-dir citations/json_opencite \
  --datasets-dir datasets \
  --skip-existing || {
  echo "ERROR: dataset-citations-judge-anchors failed; aborting before update." >&2
  exit 2
}

# 3b. Fetch citations via opencite. The pipeline reads the step 3a sidecars and
# applies the anchor gate at fetch time. Skip-existing (7d) keeps the run cheap.
#
# OPERATIONAL NOTE: `--max-age-days 7` (the `update` CLI default) skips
# citation JSONs fetched within the window, with one exception: a dataset with
# an anchor a new judgment ADDS (e.g. a data paper the enrichment used to label
# `References`, or one a failed judgment had left unjudged) is refetched the
# same night. Anchors a new judgment REMOVES are applied to every file the same
# night by the gate step below.
echo "--- update (skip-existing default 7d) ---"
# --datasets-dir lets ds-* DOI extraction reuse the dataset_description cached
# by retrieve-metadata above instead of refetching it from GitHub, which on a
# cold .fetch_state.json would otherwise exhaust the GitHub rate limit (#174).
OPENCITE_CONCURRENCY=4 \
  uv run dataset-citations-update \
    --dataset-list-file "$DATASETS_LIST" \
    --output-dir citations/ \
    --datasets-dir datasets || {
  echo "ERROR: dataset-citations-update failed; aborting before score." >&2
  exit 2
}

# 3b-gate. Re-apply the fail-closed anchor gate (#241) to EVERY citation file,
#     not just the ones `update` refetched inside its freshness window: drop
#     citations surfaced only through anchors that are not the dataset's judged
#     data paper (related work, methods, standards, unjudged) and citing works
#     older than their anchor. Offline and idempotent, so a steady-state night
#     writes nothing. Fatal: skipping it would publish ungated counts.
echo "--- gate-anchors (fail-closed anchor gate) ---"
uv run dataset-citations-gate-anchors \
  --citations-dir citations/json_opencite \
  --judgments-dir citations/anchor_judgments || {
  echo "ERROR: dataset-citations-gate-anchors failed; aborting before score." >&2
  exit 2
}

# 3b-prune. ds->on dedup (#126). A dataset imported from OpenNeuro gets an on-*
#     catalog id (its ds-* accession survives only as the on-* row's source_id),
#     so discover --source catalog emits only the on-*. But a ds<N>_citations.json
#     produced before the mirror existed lingers on disk and double-counts. Prune
#     those stale ds-* files now -- AFTER update (so the on-* mirror file exists in
#     citations/json_opencite) and BEFORE find-mentions/score/dashboard glob them.
#     Non-fatal: pruning is cleanup, and the CLI already prunes nothing on a
#     catalog failure.
echo "--- prune-mirrored (ds->on dedup) ---"
uv run dataset-citations-prune-mirrored \
  --citations-dir citations/json_opencite \
  || echo "WARN: dataset-citations-prune-mirrored failed; stale ds-* files may remain and double-count in this run's find-mentions/score/dashboard output. See the error above." >&2

# 3c. Accession-mention discovery (#169). People cite datasets by accession
#     number in text (ds*/on*/nm*, plus the OpenNeuro ds- alias for on-*),
#     not by DOI. Full-text search OpenAlex for those and fold the hits into
#     citation_details tagged discovery_method=accession_mention ("cites
#     dataset" bucket). Runs AFTER update (needs the anchor citation JSONs to
#     merge into) and BEFORE score-confidence (which then ranks the merged
#     citations; merge drops the stale confidence block when it adds new ones
#     so --skip-existing re-scores). OpenAlex-only + idempotent writes, so it
#     is non-churning on the git side (the request cost is a separate
#     constraint, see the budget note below). Guard with `|| exit 2` like the
#     other steps.
#     Budget note (#197, measured 2026-07-03): OpenAlex bills ~10 credits per request against a
#     daily allowance that resets at 00:00 UTC (10,000 credits/day with our
#     API key, so ~1,000 requests). A full pass over the corpus is ~1,979
#     requests (~2.6 per dataset, so it scales with the corpus), i.e. ~2
#     days of budget. An exhausted budget answers with a Retry-After that runs
#     to 00:00 UTC; the search gives up on a request that outlasts opencite's
#     slowest legitimate one (about two minutes with its defaults) and leaves
#     the remaining datasets for the next run, rather than letting
#     opencite sleep until the job's timeout cancels it (2026-12-03). The
#     7-day rolling window refreshes ~1/7 of the corpus per night (~280
#     requests) and --max-datasets caps the cold-start pass so the first few
#     nights stagger instead of blowing the budget.
echo "--- find-mentions (openalex accession search) ---"
uv run dataset-citations-find-mentions \
  --citations-dir citations/json_opencite \
  --max-age-days 7 \
  --max-datasets 250 || {
  echo "ERROR: dataset-citations-find-mentions failed; aborting before score." >&2
  exit 2
}

# 3d. Merge duplicate citing works (#216). The fetch path dedupes what it
#     writes, but a file produced before #216 can still carry a paper twice:
#     the same DOI under two punctuations, a concept DOI beside its versioned
#     form (10.82901/nemar.onNNNNNN vs ...v1.0.0), or a preprint beside its
#     version of record. Runs AFTER find-mentions (so newly merged mentions are
#     included) and BEFORE score-confidence, which then scores the final list;
#     the CLI drops the stale confidence block on any file it changes so
#     --skip-existing re-scores exactly those. Idempotent, so a steady-state
#     night writes nothing and adds no git churn. Non-fatal: leftover
#     duplicates inflate counts but do not corrupt anything downstream.
echo "--- dedupe (merge duplicate citing works) ---"
uv run dataset-citations-dedupe \
  --citations-dir citations/json_opencite \
  || echo "WARN: dataset-citations-dedupe failed; duplicate citing works may remain and inflate counts. See the error above." >&2

# 4. Semantic confidence scoring. --skip-existing is a small speedup
#    for unchanged citation files. Same `|| exit 2` guard as the other GPU
#    steps so an out-of-memory failure aborts cleanly instead of feeding empty scores
#    downstream.
#
#    No HuggingFace credential is required or wanted here (#217). Both
#    checkpoints are public (the workflow caches the hub between runs), and
#    `utils.model_loading` loads them with the network disabled before it will
#    consider the Hub. An EXPIRED token used to be worse than none at all: it
#    turned anonymous-readable public models into hard 401s and took down the
#    runs on 2026-09-15 and 2026-09-16.
echo "--- score-confidence ($DEVICE) ---"
uv run dataset-citations-score-confidence \
  --citations-dir citations/json_opencite \
  --datasets-dir datasets \
  --device "$DEVICE" \
  --skip-existing || {
  echo "ERROR: dataset-citations-score-confidence failed; aborting." >&2
  exit 2
}

# 5a. Sentence-transformer embeddings. Phase 2 of epic #96 (#98) moved this
#     step to hallu's GPU when full runs were the norm; now that a night only
#     embeds what changed, CPU on a GitHub runner is fast enough (#283). `--skip-existing` is consistent with
#     the rest of the pipeline; the CLI also skips via the embedding
#     registry by default, so the flag is explicit-intent rather than a
#     behavior change. Outputs land under `embeddings/`, ready for the
#     UMAP step phase 3 (#99) wires in right after this block.
#
#     Guard with `|| { exit 2; }` because the script uses `set -uo pipefail`
#     (no -e); a non-zero exit otherwise would not halt the script and we
#     would publish a citation update without refreshed embeddings.
echo "--- generate-embeddings ($DEVICE) ---"
uv run dataset-citations-generate-embeddings \
  --citations citations/json_opencite \
  --datasets datasets \
  --embeddings-dir embeddings \
  --embedding-type both \
  --device "$DEVICE" \
  --skip-existing || {
  echo "ERROR: dataset-citations-generate-embeddings failed; aborting before commit." >&2
  exit 2
}

# 5b. UMAP analysis on embeddings (closes #78 / phase 3 of epic #96). Reads
#     from `embeddings/` (produced by step 5a) and writes 2D projections +
#     similarity exports directly into `dashboard_data/`. The dashboard
#     aggregator (`dashboard/data/aggregator.py::_load_citation_similarities`)
#     globs `*similarities*.csv` at the top level of `dashboard_data/`, so
#     the CSVs MUST land flat there, NOT under a `citation_similarities/`
#     subdir, which would render the panel empty.
#
#     UMAP itself is CPU-bound and cheap. The
#     CLI has no `--skip-existing` today (output filename is timestamped,
#     see analyze_umap.py); rebuilding every run is acceptable since the
#     compute is small. `set -uo pipefail` does not abort on non-zero
#     exit, so the explicit guard prevents a half-written UMAP output from
#     poisoning the dashboard build.
echo "--- analyze-umap ---"
uv run dataset-citations-analyze-umap \
  --embeddings-dir embeddings \
  --output-dir dashboard_data \
  --embedding-type both || {
  echo "ERROR: dataset-citations-analyze-umap failed; aborting before commit." >&2
  exit 2
}

# 5c. Export UMAP coords + real labels to dashboard_data/umap_points.json for the
#     Astro maps (#140). Non-fatal: the maps degrade to empty if this is missing,
#     so a failure here should not block publishing the citation data.
echo "--- export-umap-points ---"
uv run dataset-citations-export-umap-points ||
  echo "WARN: export-umap-points failed; maps will be stale (non-fatal)."

# 5d. Export per-dataset modality from the api.nemar.org catalog to
#     dashboard_data/dataset_modalities.json for the Trends modality donut
#     (#154). Non-fatal: the chart is omitted if this is missing.
echo "--- export-modalities ---"
uv run dataset-citations-export-modalities ||
  echo "WARN: export-modalities failed; modality chart will be stale (non-fatal)."

# 6. Theme / network / temporal analyses. Epic #96 phase 5 removed these
#    invocations from `.github/workflows/deploy-dashboard.yml` on the
#    expectation that this pipeline produces them; the initial epic ship only
#    wired generate-embeddings + analyze-umap and missed these three. They
#    are CPU-only and cheap; running here keeps "this pipeline is the sole
#    producer" true so the CI verify step at deploy time finds
#    the populated dirs. Each is guarded so a single analysis failure
#    aborts cleanly under `set -uo pipefail` (no -e).
echo "--- generate-themes ---"
mkdir -p dashboard_data/themes
uv run python -m dataset_citations.analysis.generate_themes \
  --citations-dir citations/json_opencite \
  --output-dir dashboard_data/themes || {
  echo "ERROR: generate-themes failed; aborting before commit." >&2
  exit 2
}

echo "--- generate-network ---"
mkdir -p dashboard_data/network
uv run python -m dataset_citations.analysis.generate_network \
  --citations-dir citations/json_opencite \
  --output-dir dashboard_data/network || {
  echo "ERROR: generate-network failed; aborting before commit." >&2
  exit 2
}

echo "--- generate-temporal ---"
mkdir -p dashboard_data/temporal
uv run python -m dataset_citations.analysis.generate_temporal \
  --citations-dir citations/json_opencite \
  --output-dir dashboard_data/temporal || {
  echo "ERROR: generate-temporal failed; aborting before commit." >&2
  exit 2
}

echo "=== nightly $TS pipeline done; publish with scripts/publish_nightly.sh ==="
