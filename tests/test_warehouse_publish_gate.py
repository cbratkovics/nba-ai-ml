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
