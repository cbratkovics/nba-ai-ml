"""Exercise the actual Actions shell blocks with a failing dbt behind tee."""

import subprocess
from pathlib import Path

import pytest
import yaml

from nba import config


@pytest.mark.parametrize("workflow", ["nightly", "warehouse"])
@pytest.mark.parametrize("build_exit", [0, 1])
def test_export_requires_successful_build(tmp_path: Path, workflow: str, build_exit: int) -> None:
    path = config.REPO_ROOT / ".github" / "workflows" / f"{workflow}.yml"
    job = next(iter(yaml.safe_load(path.read_text())["jobs"].values()))
    (script,) = (
        s["run"] for s in job["steps"] if "dbt run-operation export_gold" in s.get("run", "")
    )
    # Scheduled event: no dispatch inputs, no network, no actual warehouse writes.
    script = script.replace("${{ inputs.rehearsal }}", "").replace(
        "${{ inputs.rehearsal_target }}", ""
    )
    stubs = """
    python() { return 0; }
    dbt() {
        echo "$*" >> calls
        if [ "$1" = build ]; then return "$BUILD_EXIT"; fi
    }
    """
    result = subprocess.run(
        ["bash", "-e", "-c", f"BUILD_EXIT={build_exit}\n" + stubs + script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == build_exit, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[0].startswith("build ")
    if build_exit:
        assert len(calls) == 1
    else:
        assert len(calls) == 2 and calls[1].startswith("run-operation export_gold ")
        assert "--target-path target/export" in calls[1]


def test_warehouse_database_stays_on_runner() -> None:
    workflows = config.REPO_ROOT / ".github" / "workflows"
    ci_steps = yaml.safe_load((workflows / "ci.yml").read_text())["jobs"]["dbt"]["steps"]
    assert not any(s.get("uses", "").startswith("actions/cache") for s in ci_steps)
    assert any("dbt build " in s.get("run", "") and "--full-refresh" in s["run"] for s in ci_steps)
    for workflow, expected in {
        "nightly": {"data/warehouse/export/", "dbt.log", "dbt-rehearsal-first-pass.log"},
        "warehouse": {"dbt.log"},
    }.items():
        jobs = yaml.safe_load((workflows / f"{workflow}.yml").read_text())["jobs"]
        (upload,) = (
            step["with"]
            for job in jobs.values()
            for step in job["steps"]
            if step.get("with", {}).get("name", "").startswith("warehouse-local-")
        )
        assert set(upload["path"].splitlines()) == expected
