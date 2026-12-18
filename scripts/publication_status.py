"""Write bounded operational evidence, even if the pipeline failed before its summary."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

SOURCES = ("daily_reports", "drift_reports", "load_manifest")


def read(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def report(env, summary, freshness):
    nightly = env["PROCESS"] == "nightly"
    issues = []
    warnings = []
    if env["OUTCOME"] != "success":
        issues.append("Workflow did not complete successfully")
    source_rows = {}
    if env.get("BUILD") == "success":
        for row in freshness.get("results") or []:
            name = row["unique_id"].split(".")[-1]
            if name in SOURCES:
                source_rows[name] = {k: row.get(k) for k in ("status", "max_loaded_at")}
        for name in SOURCES:
            state = source_rows.get(name, {}).get("status") or "unknown"
            if state != "pass":
                warnings.append(f"{name} freshness: {state}")
        if env["GOLD"] != "success" and env.get("PUBLISH") == "true":
            issues.append("Gold publication unconfirmed")
    result = {
        "process": env["PROCESS"],
        "run": f"https://github.com/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}",
        "commit": env["GITHUB_SHA"],
        "job": env["OUTCOME"],
        "build": env["BUILD"],
        "target": env.get("WAREHOUSE_TARGET") or None,
        "gold_push": env["GOLD"],
        "freshness": source_rows,
        "incidents": issues,
        "warnings": warnings,
    }
    if nightly:
        slate = summary.get("slate") or {}
        state = slate.get("status")
        day = summary.get("date")
        files = set(summary.get("products_pushed") or [])
        revision = summary.get("products_revision")
        result.update(
            run_date=day,
            slate=state,
            players=slate.get("n_players"),
            products_revision=revision,
            products=sorted(files),
            brief=summary.get("agent", {}).get("status"),
            last_residual_date=summary.get("source", {}).get("last_residual_date"),
        )
        if not summary:
            issues.append("Nightly summary unavailable. Check the first failing step")
        elif not day or not revision or f"daily_reports/{day}.json" not in files:
            issues.append("Daily report publication unconfirmed")
        if state == "ok":
            if not slate.get("n_players"):
                issues.append("Empty game slate")
            for product, suffix in (("predictions", "parquet"), ("decisions", "json")):
                expected = {f"{product}/latest.json", f"{product}/{day}.{suffix}"}
                if not revision or not expected <= files:
                    issues.append(f"Incomplete {product} publication")
            if env["BUILD"] != "success":
                issues.append("Game-night warehouse build unconfirmed")
        elif state == "preserved":
            warnings.append("Rerun retained the original forecast and decisions")
            if (
                not slate.get("n_players")
                or summary.get("decisions", {}).get("status") != "preserved"
            ):
                issues.append("Original slate or decisions unconfirmed")
        elif summary and state != "no_games":
            issues.append("No usable schedule or slate outcome")
        if summary and (result["brief"] != "ok" or "brief/latest.json" not in files):
            warnings.append("Latest brief missing or degraded")
        if summary.get("source", {}).get("stalled"):
            warnings.append("Box score delivery stalled")
    result["status"] = "incident" if issues else "warning" if warnings else "ok"
    return result


def main():
    result = report(
        os.environ, read("data/nightly_summary.json"), read("dbt/target/freshness/sources.json")
    )
    result["checked_at"] = datetime.now(UTC).isoformat()
    Path("publication-status.json").write_text(json.dumps(result, indent=2) + "\n")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as out:
        print(f"## Publication status: {result['status']}\n", file=out)
        print(
            f"[Run]({result['run']}) · Build: {result['build']} "
            f"· Gold push: {result['gold_push']}\n",
            file=out,
        )
        if result["process"] == "nightly":
            print(
                f"Date: {result['run_date']} · Slate: {result['slate']} "
                f"· Players: {result['players']} "
                f"· Product revision: {result['products_revision']}\n",
                file=out,
            )
        for name, item in result["freshness"].items():
            print(f"- {name}: {item['status']}, latest timestamp {item['max_loaded_at']}", file=out)
        for item in result["incidents"] + result["warnings"]:
            print(f"- {item}", file=out)
            print(f"::warning title=Publication status::{item}")
        print(
            "\n[Recovery checklist](https://github.com/cbratkovics/nba-ai-ml/blob/main/docs/RUNBOOK.md#recovering-a-missing-nightly-publication)",
            file=out,
        )


if __name__ == "__main__":
    main()
