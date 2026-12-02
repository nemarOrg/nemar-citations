"""Static and syntax checks on the nightly pipeline and rerun scripts.

Phase 4 (#88) wired `dataset-citations-judge-anchors` into the nightly
pipeline. Since #241 the judge is Claude Sonnet 5.5 through the `claude` CLI,
and the judge CLI health-checks it with one real judgment (exit 2 on failure;
covered by tests/test_cli_judge_anchors.py). The scripts must therefore pin the
judge model, abort with exit 2 when the judge step fails, and never reference
the retired Ollama preflight again: that probe passed while every judgment
failed, which is how the September 2026 inflation happened.

The syntax checks run the real `bash -n`. The pipeline script itself cannot run
in a test (every step calls live services, and it pushes and opens a PR), so its failure
guards are checked structurally; the rerun helper runs for real against a
stand-in `uv` on PATH that fails a chosen step.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

CRON_SCRIPT = Path(__file__).parent.parent / "scripts" / "nightly_pipeline.sh"
RERUN_SCRIPT = Path(__file__).parent.parent / "scripts" / "pipeline_rerun.sh"


def _command_block(text: str, command: str) -> str:
    """The shell statement that runs `uv run <command>`, up to its blank line."""
    start = text.index(f"uv run {command}")
    end = text.find("\n\n", start)
    return text[start : end if end != -1 else len(text)]


def _assert_fatal(text: str, command: str) -> None:
    """The step is OR-ed with an explicit `exit 2`: the scripts use
    `set -uo pipefail` (no -e), so without it a failure would not stop them."""
    block = _command_block(text, command)
    assert "|| {" in block, f"{command} lost its failure guard"
    assert "exit 2" in block.split("|| {", 1)[1], f"{command} guard does not exit 2"


def test_cron_script_pins_the_claude_judge() -> None:
    text = CRON_SCRIPT.read_text()
    assert 'ANCHOR_JUDGE_MODEL="${ANCHOR_JUDGE_MODEL:-claude-sonnet-5-5}"' in text
    _assert_fatal(text, "dataset-citations-judge-anchors")
    # The judge must run before the fetch that reads its sidecars.
    assert text.index("uv run dataset-citations-judge-anchors") < text.index(
        "uv run dataset-citations-update"
    )


def test_gate_runs_right_after_update_and_is_fatal() -> None:
    """The anchor gate must run on every file before anything scores or
    publishes them, and a failure must abort rather than publish ungated."""
    text = CRON_SCRIPT.read_text()
    update_idx = text.index("uv run dataset-citations-update")
    gate_idx = text.index("uv run dataset-citations-gate-anchors")
    score_idx = text.index("uv run dataset-citations-score-confidence")
    assert update_idx < gate_idx < score_idx
    for command in ("dataset-citations-update", "dataset-citations-gate-anchors"):
        _assert_fatal(text, command)


def _rerun(tmp_path: Path, mode: str, failing: str) -> subprocess.CompletedProcess:
    """Run the rerun helper with a stand-in `uv` that fails on `failing`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/bin/sh\ncase "$*" in *"$FAIL_CMD"*) exit 1 ;; esac\nexit 0\n', "utf-8"
    )
    uv.chmod(0o755)
    (tmp_path / "ids.txt").write_text("nm000275\n", "utf-8")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REPO_DIR": str(tmp_path),
        "DATASETS_LIST": str(tmp_path / "ids.txt"),
        "GITHUB_TOKEN": "unused",
        "FAIL_CMD": failing,
    }
    return subprocess.run(
        ["bash", str(RERUN_SCRIPT), mode],
        capture_output=True,
        text=True,
        env=env,
        check=False,  # the tests assert on returncode themselves
        timeout=30,
    )


def test_rerun_stops_on_a_failed_judge(tmp_path: Path) -> None:
    result = _rerun(tmp_path, "--judge-only", "dataset-citations-judge-anchors")
    assert result.returncode == 2, result.stderr


def test_rerun_stops_before_the_gate_when_update_fails(tmp_path: Path) -> None:
    result = _rerun(tmp_path, "--update-only", "dataset-citations-update")
    assert result.returncode == 2, result.stderr
    assert "dataset-citations-gate-anchors" not in result.stdout


def test_rerun_stops_on_a_failed_gate(tmp_path: Path) -> None:
    result = _rerun(tmp_path, "--update-only", "dataset-citations-gate-anchors")
    assert result.returncode == 2, result.stderr
    assert "dataset-citations-gate-anchors" in result.stdout


def test_rerun_update_only_succeeds_when_every_step_does(tmp_path: Path) -> None:
    result = _rerun(tmp_path, "--update-only", "no-such-step")
    assert result.returncode == 0, result.stderr


def test_scripts_no_longer_probe_ollama() -> None:
    for script in (CRON_SCRIPT, RERUN_SCRIPT):
        text = script.read_text()
        assert "/api/tags" not in text, f"{script.name} still probes Ollama"
        assert "OLLAMA_" not in text, f"{script.name} still reads OLLAMA_* vars"


def test_cron_script_bash_syntax_clean() -> None:
    """`bash -n` parses the script without errors."""
    result = subprocess.run(
        ["bash", "-n", str(CRON_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,  # the test asserts on returncode itself
        timeout=10,
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"


def test_rerun_script_bash_syntax_clean() -> None:
    """`bash -n` parses the rerun helper without errors."""
    result = subprocess.run(
        ["bash", "-n", str(RERUN_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,  # the test asserts on returncode itself
        timeout=10,
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"


def test_rerun_script_supports_judge_only_flag() -> None:
    """The --judge-only flag must be recognised (regression guard for #88)."""
    text = RERUN_SCRIPT.read_text()
    assert "--judge-only" in text
    assert "dataset-citations-judge-anchors" in text


def test_cron_script_wires_generate_embeddings() -> None:
    """Phase 2 of epic #96 (#98) runs embeddings in the pipeline after scoring.

    Catches accidental removal of the embeddings step or its guard.
    """
    text = CRON_SCRIPT.read_text()
    assert "dataset-citations-generate-embeddings" in text, (
        "generate-embeddings step missing from nightly_pipeline.sh"
    )
    # The device is chosen at run time (#283): a hard-coded `cuda` fails on
    # the CPU-only GitHub runner the pipeline now runs on.
    assert "--device cuda" not in text, "the device must not be hard-coded"
    assert '--device "$DEVICE"' in text
    assert 'DEVICE="${PIPELINE_DEVICE:-auto}"' in text
    assert "--skip-existing" in text, (
        "embeddings step must pass --skip-existing for cron parity"
    )
    # The step has to sit AFTER score-confidence so confidence scores are
    # available for the citation-embedding confidence filter.
    score_idx = text.index("dataset-citations-score-confidence")
    embed_idx = text.index("dataset-citations-generate-embeddings")
    assert score_idx < embed_idx, (
        "generate-embeddings must run after score-confidence in the cron"
    )


def test_rerun_script_supports_embeddings_only_flag() -> None:
    """The --embeddings-only flag must be recognised (regression guard for #98)."""
    text = RERUN_SCRIPT.read_text()
    assert "--embeddings-only" in text
    assert "dataset-citations-generate-embeddings" in text


def test_cron_script_invokes_analyze_umap() -> None:
    """UMAP step must be wired into the nightly pipeline (#99 / closes #78).

    The output dir must be flat `dashboard_data/` (NOT a subdir) so the
    dashboard aggregator's `*similarities*.csv` glob picks up the CSVs.
    """
    text = CRON_SCRIPT.read_text()
    assert "dataset-citations-analyze-umap" in text, (
        "analyze-umap step missing from nightly_pipeline.sh"
    )
    # The flag-and-value pair must appear with `dashboard_data` as the
    # exact target — a `dashboard_data/citation_similarities/` subdir
    # would silently produce an empty Citation Similarities panel.
    umap_block_start = text.index("--- analyze-umap ---")
    umap_block = text[umap_block_start : umap_block_start + 600]
    assert "--output-dir dashboard_data" in umap_block, (
        "UMAP output must target `dashboard_data/` directly (the aggregator's "
        "non-recursive *similarities*.csv glob lives there)."
    )
    assert "citation_similarities/" not in umap_block, (
        "UMAP output must NOT nest under a citation_similarities/ subdir — "
        "see #78 root cause."
    )
    # Same explicit-guard contract as the judge-anchors and update steps:
    # `set -uo pipefail` (no -e) means a non-zero exit does not halt the script
    # unless we OR it with an explicit exit.
    assert "exit 2" in umap_block, (
        "analyze-umap step must guard with `|| { ...; exit 2; }` because "
        "the cron uses `set -uo pipefail` (no -e)."
    )


def test_rerun_script_supports_umap_only_flag() -> None:
    """The --umap-only flag must be recognised (regression guard for #99)."""
    text = RERUN_SCRIPT.read_text()
    assert "--umap-only" in text
    assert "dataset-citations-analyze-umap" in text
    assert 'MODE="umap"' in text, "rerun helper must map --umap-only to umap mode"
    # Full-mode should call the UMAP step after score_confidence so we keep the
    # pipeline + rerun stage ordering identical.
    full_block_start = text.index("  full)")
    full_block = text[full_block_start : full_block_start + 400]
    assert "score_confidence" in full_block
    assert "umap_analysis" in full_block
    assert full_block.index("score_confidence") < full_block.index("umap_analysis"), (
        "umap_analysis must run after score_confidence in the rerun helper's "
        "full mode (matches cron ordering)."
    )


# The theme/network/temporal analyses produced by the cron and required by
# deploy-dashboard.yml's verify step. PR #108 added them to the cron only; the
# tests below keep the rerun helper in sync so manual recovery can satisfy the
# deploy gate (issue #113).
_ANALYSIS_MODULES = (
    "dataset_citations.analysis.generate_themes",
    "dataset_citations.analysis.generate_network",
    "dataset_citations.analysis.generate_temporal",
)


def test_cron_script_wires_analysis_stages() -> None:
    """Catch accidental removal of the themes/network/temporal stages."""
    text = CRON_SCRIPT.read_text()
    for module in _ANALYSIS_MODULES:
        assert module in text, f"{module} missing from nightly_pipeline.sh"


def test_rerun_full_mode_matches_cron_analysis_stages() -> None:
    """Every analysis stage in the cron must also be in the rerun helper.

    Otherwise an operator recovering via scripts/pipeline_rerun.sh produces an
    incomplete dashboard_data/ tree and deploy-dashboard.yml's verify fails.
    """
    rerun = RERUN_SCRIPT.read_text()
    for module in _ANALYSIS_MODULES:
        assert module in rerun, (
            f"{module} is in the cron but missing from pipeline_rerun.sh; "
            "manual recovery would not satisfy deploy-dashboard.yml's verify"
        )


def test_rerun_script_supports_analysis_only_flag() -> None:
    """The --analysis-only flag must run the three analysis stages (issue #113)."""
    text = RERUN_SCRIPT.read_text()
    assert "--analysis-only" in text
    assert 'MODE="analysis"' in text, (
        "rerun helper must map --analysis-only to analysis mode"
    )


def test_rerun_full_mode_runs_analysis_after_umap() -> None:
    """Full mode must run the analysis stages after UMAP, matching cron order."""
    text = RERUN_SCRIPT.read_text()
    full_block_start = text.index("  full)")
    full_block = text[full_block_start : full_block_start + 600]
    for fn in (
        "umap_analysis",
        "themes_analysis",
        "network_analysis",
        "temporal_analysis",
    ):
        assert fn in full_block, f"{fn} missing from rerun full mode"
    assert full_block.index("umap_analysis") < full_block.index("themes_analysis"), (
        "analysis stages must run after umap_analysis in the rerun helper's full mode"
    )


def test_no_pipeline_script_uses_the_retired_plural_flag():
    """Regression for #94.

    The flag was harmonized to `--dataset-list-file` and `pipeline_rerun.sh` was
    missed on the first pass. That script is the manual recovery path, so a
    stale flag there fails exactly when someone is rescuing a broken night.
    """
    for script in (CRON_SCRIPT, RERUN_SCRIPT):
        text = script.read_text(encoding="utf-8")
        assert "--datasets-list-file" not in text, (
            f"{script.name} still uses the retired flag spelling"
        )


def test_judge_anchors_invocations_use_the_canonical_flag():
    for script in (CRON_SCRIPT, RERUN_SCRIPT):
        text = script.read_text(encoding="utf-8")
        if "dataset-citations-judge-anchors" not in text:
            continue
        assert "--dataset-list-file" in text, (
            f"{script.name} calls judge-anchors without the canonical flag"
        )


WORKFLOW = (
    Path(__file__).parent.parent / ".github" / "workflows" / "nightly-pipeline.yml"
)
PUBLISH_SCRIPT = Path(__file__).parent.parent / "scripts" / "publish_nightly.sh"


def _step(text: str, name: str) -> str:
    """The workflow step called `name`, up to the next step."""
    start = text.index(f"- name: {name}")
    end = text.find("\n      - name:", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_workflow_takes_every_credential_from_secrets() -> None:
    """#283: the pipeline went dark when it depended on host logins. The
    judge's login and the publishing identity must both come from secrets."""
    text = WORKFLOW.read_text(encoding="utf-8")
    run = _step(text, "Run the pipeline")
    assert "CLAUDE_CODE_OAUTH_TOKEN: ${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}" in run
    assert "scripts/nightly_pipeline.sh" in run


def test_workflow_publishes_with_a_fresh_app_token() -> None:
    """An App token lasts one hour and the pipeline can run longer, so the
    token is minted after the pipeline step, right before publishing. And it
    must be the App token: a PR merged under the job's GITHUB_TOKEN never
    triggers deploy-dashboard.yml."""
    text = WORKFLOW.read_text(encoding="utf-8")
    run_at = text.index("- name: Run the pipeline")
    mint_at = text.index("uses: actions/create-github-app-token")
    publish = _step(text, "Publish the data PR")
    assert run_at < mint_at < text.index("- name: Publish the data PR")
    assert "GH_TOKEN: ${{ steps.app-token.outputs.token }}" in publish
    assert "gh auth setup-git" in publish
    assert "scripts/publish_nightly.sh" in publish
    assert "persist-credentials: false" in text


def test_freshness_state_is_tracked_and_published_with_the_data() -> None:
    """The state commits with the data, so it reaches main only when the data
    does. Ignoring it again would make every runner start cold."""
    repo = Path(__file__).parent.parent
    for name in (
        "citations/.fetch_state.json",
        "citations/json_opencite/.mention_state.json",
    ):
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", name],
            cwd=repo,
            check=False,  # exit 1 means "not ignored", which is the pass case
            timeout=10,
        )
        assert ignored.returncode == 1, f"{name} is gitignored"
    assert "git add citations/" in PUBLISH_SCRIPT.read_text(encoding="utf-8")


def test_publish_detects_new_files_not_just_modified_ones() -> None:
    """`git diff --quiet` ignores untracked files, so a night that only added
    a dataset would publish nothing."""
    text = PUBLISH_SCRIPT.read_text(encoding="utf-8")
    assert "git status --porcelain --" in text
    assert "git diff --quiet" not in text


def test_publish_script_bash_syntax_clean() -> None:
    result = subprocess.run(
        ["bash", "-n", str(PUBLISH_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,  # the test asserts on returncode itself
        timeout=10,
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"
