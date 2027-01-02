"""Only observed private capture times and verified pregame forecasts enter summaries."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nba import config
from nba.decisions import lab_evaluation as ev
from tests.test_slate_lab import DAY, ISSUED, player, quote, result


def _private(monkeypatch, records):
    paths = {f"captures/{d}.json": r for d, r in records.items()}
    available = [*paths, f"lines/{DAY}.parquet", "captures/unrelated.json"]
    info = SimpleNamespace(
        private=True, sha="pinned", siblings=[SimpleNamespace(rfilename=p) for p in available]
    )

    def download(repo, *, repo_type, revision, allow_patterns, local_dir, token):
        assert repo == config.HF_LINES_REPO and repo_type == "dataset"
        assert revision == "pinned" and token == "test-token"
        assert sorted(allow_patterns) == sorted(paths)
        for path in allow_patterns:
            dest = Path(local_dir) / path
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(json.dumps(paths[path]))

    monkeypatch.setattr(config, "hf_token", lambda: "test-token")
    monkeypatch.setattr(ev, "snapshot_download", download)
    return SimpleNamespace(dataset_info=lambda repo: info)


def _capture(day=DAY, **changes):
    return (
        dict(
            date=day,
            status="captured",
            trigger="schedule",
            snapshot_at_utc=f"{day}T20:43:17Z",
            n_calls_ok=1,
            n_lines=15,
            notes=["private"],
        )
        | changes
    )


def test_coverage_uses_pinned_records_and_actual_start_even_after_midnight_utc(monkeypatch):
    first, missing = "2027-01-01", "2027-01-03"
    api = _private(
        monkeypatch,
        {DAY: _capture(snapshot_at_utc="2027-01-02T19:12:51-05:00"), first: _capture(first)},
    )
    days = [dict(date=d) for d in (missing, DAY, first, DAY)]
    assert ev.coverage(api, days, {first: (), "2027-01-04": ()}) == dict(
        dates=3,
        archived=1,
        captures=2,
        latestDate=DAY,
        latestAt="2027-01-03T00:12:51+00:00",
        afterScheduleMinutes=252,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"status": "decided"},
        {"status": "refused"},
        {"n_calls_ok": 0},
        {"n_lines": 0},
        {"trigger": "manual"},
        {"date": "2027-01-01"},
        {"snapshot_at_utc": None},
        {"snapshot_at_utc": "2027-01-02T20:00:00"},
        {"snapshot_at_utc": "2027-01-03T05:00:00Z"},
    ],
)
def test_no_assumed_capture_time_when_evidence_is_incomplete(monkeypatch, change):
    api = _private(monkeypatch, {DAY: _capture() | change})
    assert ev.coverage(api, [dict(date=DAY)], {}) == dict(
        dates=1, archived=0, captures=0, latestDate=None, latestAt=None, afterScheduleMinutes=None
    )


def test_early_dispatch_is_signed_and_unknown_or_public_revisions_are_refused(monkeypatch):
    api = _private(
        monkeypatch, {DAY: _capture(trigger="dispatch", snapshot_at_utc="2027-01-02T19:32:00Z")}
    )
    days = [dict(date=DAY)]
    assert ev.coverage(api, days, {})["afterScheduleMinutes"] == -28
    info = api.dataset_info(config.HF_LINES_REPO)
    info.private = False
    with pytest.raises(ValueError, match="pinned private"):
        ev.coverage(api, days, {})
    info.private, info.sha = True, None
    with pytest.raises(ValueError, match="pinned private"):
        ev.coverage(api, days, {})


def test_coverage_does_not_fetch_an_unbounded_or_empty_window(monkeypatch):
    api = _private(monkeypatch, {})
    assert ev.coverage(None, [], {})["dates"] == 0
    assert ev.coverage(api, [dict(date=DAY)], {})["latestAt"] is None
    with pytest.raises(ValueError, match="bounded"):
        ev.coverage(None, [dict(date=str(d.date())) for d in pd.date_range(DAY, periods=31)], {})


@pytest.mark.parametrize(
    "change",
    [
        {"id": 2},
        {"home": False},
        {"opponent": "CLE"},
        {"generated": "2027-01-02T17:59:59Z"},
        {"generated": None},
        {"preTip": False},
        {"qualified": False},
    ],
)
def test_replaced_or_unverifiable_forecast_is_not_given_credit(change):
    assert ev._event(player(), ISSUED, result() | change, SimpleNamespace(**quote())) == "excluded"


@pytest.mark.parametrize(
    "change",
    [
        {"snapshot_at_utc": "2027-01-02T20:00:00"},
        {"line_last_update_utc": "2027-01-02T19:59:00"},
        {"commence_time_utc": "2027-01-02T23:30:00"},
        {"commence_time_utc": "2027-01-03T05:00:00Z"},
        {"player_id": 2},
        {"team": None},
        {"over_price": 120, "under_price": 120},
        {"away_team": pd.NA},
    ],
)
def test_unverified_quote_is_excluded(change):
    q = SimpleNamespace(**(quote() | change))
    assert ev._event(player(), ISSUED, result(), q) == "excluded"


def test_forecast_age_at_observation_and_all_issue_clocks_are_verified():
    q = SimpleNamespace(**quote())
    assert ev._event(player(), ISSUED.tz_localize(None), result(), q) == "excluded"
    for generated in ("2027-01-02T18:00:00", "2027-01-01T07:59:59Z", "malformed"):
        p, r = dict(player(), generated=generated), dict(result(), generated=generated)
        assert ev._event(p, ISSUED, r, q) == "excluded"
    p = dict(player(), generated="2027-01-01T08:00:00Z")
    r = dict(result(), generated="2027-01-01T03:00:00-05:00")
    assert ev._event(p, ISSUED, r, q)[0] == pytest.approx(50 / 90)


def test_provider_event_id_must_match_a_provisional_game():
    p, r = dict(player(), game="evt:123"), dict(result(), game="evt:123")
    q = SimpleNamespace(**quote(), event_id="456")
    assert ev._event(p, ISSUED, r, q) == "excluded"
    q.event_id = "123"
    assert ev._event(p, ISSUED, r, q)[0] == pytest.approx(50 / 90)


def test_dates_include_only_those_contributing_to_probability_metrics():
    def dated(record, day):
        return json.loads(json.dumps(record).replace(DAY, day))

    days, archives, lines = [], {}, {}
    for day, line in ((DAY, 1), ("2027-01-03", 2), ("2027-01-04", 1.5)):
        days.append(dict(date=day, rows=[dated(result(i), day) for i in (1, 2)]))
        archives[day] = (pd.Timestamp(f"{day}T18:01Z"), [dated(player(i), day) for i in (1, 2)])
        lines[day] = pd.DataFrame([dated(dict(quote(i), line=line), day) for i in (1, 2)])
    assert ev.prospective(days, archives, lines) == dict(
        n=4, dates=2, counts={"push": 2}, metrics=None
    )
