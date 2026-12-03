# Automated Citation Updates

## Overview

The pipeline runs nightly in GitHub Actions,
in `.github/workflows/nightly-pipeline.yml`, on GitHub's own runners (#283).
`scripts/nightly_pipeline.sh` is the single producer of citation data,
embeddings and analysis outputs.

```
nightly-pipeline.yml (11:00 UTC, daily; also workflow_dispatch)
  -> discover -> retrieve-metadata -> judge-anchors -> update (opencite fetch)
  -> gate-anchors -> prune-mirrored -> find-mentions -> dedupe -> score-confidence
  -> generate-embeddings -> analyze-umap -> themes / network / temporal
  -> commit to auto-update/<timestamp> -> PR -> auto-merge on green CI
  -> close older open nightly PRs (superseded)
       |
       v
  push to main triggers .github/workflows/deploy-dashboard.yml
  -> builds the HTML and deploys to Cloudflare Pages
```

Until 2026-11 the same script ran from a cron on hallu, the GPU host.
That depended on two personal logins on the machine, `claude` and `gh`,
and both broke in November 2026:
the `claude` session expired, then a fresh `gh auth login` moved the token into the system keyring, which cron cannot read.
The dashboard stayed frozen at 2026-11-19 while every run failed.
Credentials now come only from repository secrets.

The job runs on hallu's GPU through a self-hosted runner,
not on a GitHub runner.
The first run on GitHub's CPU runners (2026-12-02) fetched all 893 datasets in 77 minutes,
then timed out in `score-confidence` at about 46 seconds a citation.
The repository variable `PIPELINE_RUNNER` holds the runner label, `hallu-gpu`;
unset, the job falls back to `ubuntu-latest`.
The script picks `cuda`, `mps` or `cpu` at run time (`PIPELINE_DEVICE` overrides).

The runner lives at `/mnt/local/actions-runner-citations` on hallu
and runs as the systemd user service `gh-runner-nemar-citations` (lingering is on, so it survives logout and reboot).
Check it with `systemctl --user status gh-runner-nemar-citations` on hallu,
or `gh api repos/nemarOrg/nemar-citations/actions/runners`.
Credentials still come only from repository secrets:
the job keeps the `claude` CLI and its config in its temp directory and the models in the runner's tool cache,
so it reads nothing from, and writes nothing to, the host user's own logins or caches.

## Setup

Repository secrets:

- `CLAUDE_CODE_OAUTH_TOKEN`: the anchor judge's login, made once with `claude setup-token`.
  The judge is Claude Sonnet 5.5 (`ANCHOR_JUDGE_MODEL`, default `claude-sonnet-5-5`).
  A judge or prompt change re-judges every anchor once, on the order of a thousand calls;
  steady-state nights judge only new, relabeled, or failed anchors.
- `NEMAR_APP_ID`, `NEMAR_APP_PRIVATE_KEY`: the nemar-bot GitHub App,
  which pushes the data branch and opens the PR (`scripts/publish_nightly.sh`).
  It has to be an App token: a PR merged under the built-in `GITHUB_TOKEN` does not trigger other workflows,
  so `deploy-dashboard.yml` would never run and the dashboard would go stale behind green runs.
  An App token expires after one hour, so it is minted after the pipeline step, just before publishing.
  The pipeline itself reads GitHub with the job's own token, which lasts the whole job.
- Optional, to raise opencite's limits: `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `PUBMED_API_KEY`.
  `OPENCITE_DISABLED_SOURCES` turns a source off without a code change.

**No HuggingFace credential.** Both sentence-transformer checkpoints are public;
the workflow caches the hub between runs,
and `utils/model_loading.py` tries the cache with the network disabled before the Hub.
Do not add `HF_TOKEN` expecting it to help: an *expired* token is worse than none,
because it turns an anonymous-readable public repo into a hard 401.
That took the pipeline down on 2026-09-15 and 2026-09-16 (issue #217).

## Freshness State

`update` and `find-mentions` record when they last checked each dataset,
in `citations/.fetch_state.json` and `citations/json_opencite/.mention_state.json`.
A fresh runner starts from the repository alone,
so both files are tracked and commit with the data in the nightly PR.
They reach `main` only when the data does:
a run whose PR never merges does not mark its datasets fresh.
The cost is that nearly every night opens a PR, since the timestamps change even when no citation does.
`deploy-dashboard.yml` ignores the mention-state file, so a state-only night does not redeploy.

## Safety Properties

- **One run at a time.** The workflow's concurrency group queues a second run
  instead of cancelling the first.
- **Fresh tree.** Each run checks out a fresh `main`.
  A run that aborts before its commit loses its work and starts over the next night.
- **Guarded steps.** The script uses `set -uo pipefail` without `-e`, so every
  step carries an explicit `|| { exit 2; }`. Cleanup steps (`prune-mirrored`,
  `dedupe`, the export steps) warn instead, since they cannot corrupt anything
  downstream.
- **No-op exit.** If nothing under the data directories changed (new files included),
  `publish_nightly.sh` exits 0 before committing.
  With the freshness state tracked, that is rare.

## Logs

Runs are at https://github.com/nemarOrg/nemar-citations/actions/workflows/nightly-pipeline.yml.

```bash
gh run list --workflow=nightly-pipeline.yml
gh run view <id> --log-failed
```

Each step announces itself as `--- <step> ---`, so the first `ERROR` after the
last such line identifies where a run died.
A deterministic failure reproduces exactly on every night,
so the same step failing night after night means the pipeline is wedged, not flaky.

## Monitoring

- Merged `auto-update/<timestamp>` PRs.
  A gap longer than a day or two means the run is aborting before its commit,
  or its PRs are not merging (see Troubleshooting).
- `dashboard.nemar.org/citations/` for the deployed result.
  Its `api/` manifests are `index.json`, which nemar-cli pulls daily, and `data-papers.json`, which nemar-cli pulls the same way (`data-papers-sync`, nemarOrg/nemar-citations#250, shipped in nemar-cli 0.10.11).
  See `.rules/cross_repo.md`.

## Troubleshooting

**No auto-update PR for several days.** Read the most recent log, find the last
`--- <step> ---` before the error. Known wedges:

- `dataset-citations-update` exiting 3 means every processed dataset returned a
  transient API-failure status. If the same small set of datasets is processed
  every night, check whether their statuses are genuinely transient rather than
  permanent properties of their anchor DOIs (issue #217).
- A model-loading failure in `score-confidence` should no longer be possible
  from a credential problem; if one appears, check the Hub is reachable from the
  runner, or delete the `hf-hub-*` Actions cache so the next run downloads clean.

**Judge unavailable.** `judge-anchors` runs one real judgment as its health
check and exits 2 if the `claude` CLI is missing, logged out, or rejects the
model, which here usually means `CLAUDE_CODE_OAUTH_TOKEN` expired or was revoked. It also exits 2 when 10 judgments fail in a row, a sidecar cannot be
written, or the judge, opencite, or the anchor source fails on more than 10%
(`--max-failure-share`) of its fresh calls (anchors failing again as on their
previous run do not count); the run then stops before `update`, so yesterday's data stays live.
Replace the secret with a new `claude setup-token` token and dispatch the workflow. Even if a judgment is missing, nothing inflates: the anchor
gate fails closed, so an unjudged anchor never contributes citations (issue
#241). A dataset that lost citations to a judgment failed below those
thresholds recovers on its own: once the anchor is judged a data paper, the
next `update` refetches that dataset without waiting for its 7-day window.

**Gate sweep aborted.** `gate-anchors` writes nothing and exits 1 when a
citation file or a sidecar is unreadable (a merge conflict, a truncated
write), when `--judgments-dir` is missing or empty, or when more than half of
the datasets that need a judgment have no sidecar from the trusted judge (the
judge did not run, or ran as another model). Repair the file, or confirm the
judge ran, then rerun; `--max-missing-share 1` overrides the last check for a
deliberate run.
**A nightly PR is open but not merging.**
Its CI failed, or the run could not enable auto-merge
(the log shows `ERROR: could not enable auto-merge`).
Fix the cause on `main`; the PR does not need rescuing.
Each nightly run starts from `main`, so the next night's PR carries the full state of a fresh run,
and once it is open the run closes every older open nightly PR as superseded.
That cleanup runs only on a night that reaches PR creation,
so an aborted night or one with no data changes leaves older PRs open.
Branches not in the pipeline's `auto-update/<UTC timestamp>` form are never closed.

**Exit codes.** `nightly_pipeline.sh` exits 2 when a pipeline step fails, and 0 otherwise.
`publish_nightly.sh` exits 0 on success or when there is nothing to commit, and 2 when the push or PR creation fails,
and also when tonight's PR is open but enabling auto-merge or closing a superseded PR failed;
in that case it finishes the cleanup first, and the last log line says `published ... with errors`.

**Manual run.** Dispatch the workflow; the concurrency group queues it behind a run in progress:

```bash
gh workflow run nightly-pipeline.yml
```

Mind the rate-limit budget: a full pass over the corpus costs roughly two days
of the OpenAlex accession-search allowance, so avoid re-running it casually.

## Schedule Customization

Edit the `schedule` cron in `.github/workflows/nightly-pipeline.yml`.
The script itself takes no schedule argument.
