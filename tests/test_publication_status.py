from scripts.publication_status import SOURCES, report

ENV = dict(
    PROCESS="nightly",
    GITHUB_REPOSITORY="owner/repo",
    GITHUB_RUN_ID="42",
    GITHUB_SHA="abc",
    BUILD="success",
    OUTCOME="success",
    GOLD="success",
    PUBLISH="true",
)
FRESH = {"results": [{"unique_id": f"source.test.{name}", "status": "pass"} for name in SOURCES]}
DAY = "2026-12-04"
DAILY = [f"daily_reports/{DAY}.json", "brief/latest.json"]
SLATE = dict(
    date=DAY,
    slate=dict(status="ok", n_players=12),
    products_revision="revision",
    agent=dict(status="ok", error="private diagnostics"),
    products_pushed=[
        *DAILY,
        f"predictions/{DAY}.parquet",
        "predictions/latest.json",
        f"decisions/{DAY}.json",
        "decisions/latest.json",
    ],
)


def test_failure_without_summary_and_no_game_are_distinct():
    skipped = dict(ENV, BUILD="skipped", GOLD="skipped")
    failed = report(dict(skipped, OUTCOME="failure"), {}, {})
    assert failed["status"] == "incident" and failed["products_revision"] is None
    quiet = dict(SLATE, slate={"status": "no_games"}, products_pushed=DAILY)
    assert report(skipped, quiet, {})["status"] == "ok"
    assert report(skipped, dict(quiet, slate={"status": "no_schedule"}), {})["status"] == "incident"


def test_game_publication_needs_dated_pointers_and_warehouse():
    assert report(ENV, SLATE, FRESH)["status"] == "ok"
    for name in SLATE["products_pushed"]:
        if name == "brief/latest.json":
            continue
        partial = dict(SLATE, products_pushed=[p for p in SLATE["products_pushed"] if p != name])
        assert report(ENV, partial, FRESH)["status"] == "incident"
    for change in [dict(products_revision=None), dict(slate=dict(status="ok", n_players=0))]:
        assert report(ENV, dict(SLATE, **change), FRESH)["status"] == "incident"
    result = report(dict(ENV, GOLD="failure"), SLATE, FRESH)
    assert result["status"] == "incident" and result["products_revision"] == "revision"
    assert "private diagnostics" not in str(result)


def test_source_and_optional_brief_warnings_do_not_erase_publication():
    weekly = dict(ENV, PROCESS="warehouse", GOLD="skipped", PUBLISH="false")
    assert report(weekly, {}, FRESH)["status"] == "ok"
    assert report(weekly, {}, {})["status"] == "warning"
    stale = {"results": [dict(r, status="error") for r in FRESH["results"]]}
    result = report(ENV, dict(SLATE, agent=dict(status="agent_unavailable")), stale)
    assert len(result["warnings"]) == 4 and result["status"] == "warning"
    assert result["products_revision"] == "revision"


def test_rerun_reports_preservation_separately_from_new_publication():
    prior = dict(
        SLATE,
        products_pushed=DAILY,
        slate={"status": "preserved", "n_players": 12},
        decisions={"status": "preserved"},
    )
    assert report(ENV, prior, FRESH)["status"] == "warning"
    assert report(ENV, dict(prior, decisions={}), FRESH)["status"] == "incident"
