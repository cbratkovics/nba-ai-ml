"""Joint probabilities need matches, pre-tip evidence and paired outcomes."""

import json
from datetime import date, datetime, timedelta

import pytest

from nba.decisions import joint_evaluation as joint


def _game(day, i, hit):
    rows = []
    for home in (True, False):
        team, opponent = ("A", "B") if home else ("B", "A")
        rows.append(
            dict(
                id=2 * i + int(home) + 1,
                date=day,
                game=f"{day}/{i}",
                home=home,
                team=team,
                opponent=opponent,
                qualified=True,
                preTip=True,
                tip=day + "T23:00:00Z",
                generated=day + "T14:00:00Z",
                avgMinutes=30,
                pred={"pts": 20.0},
                baseline={"pts": 20.1},
                status="scored",
                actual={"pts": 26 if hit else 15},
            )
        )
    return rows


def _day(i):
    day = (date(2027, 1, 1) + timedelta(days=i)).isoformat()
    return {"date": day, "rows": [r for game in range(6) for r in _game(day, game, game < 3)]}


def _archive(n=5):
    day = _day(n)
    rows = day["rows"][:2]
    frozen = joint.freeze(rows, [_day(i) for i in range(n)])
    stamp = datetime.fromisoformat(day["date"] + "T15:00:00+00:00")
    return frozen[0], rows, stamp


def test_freeze_selects_by_forecast_and_id_and_ignores_same_date_and_future():
    prior = [_day(i) for i in range(5)]
    rows = _day(5)["rows"][:2]
    rows += [dict(rows[0], id=500), dict(rows[1], id=501, qualified=False, pred={"pts": 50.0})]
    (a,) = joint.freeze(list(reversed(rows)), prior + [_day(5), _day(6)])
    assert [leg["id"] for leg in a["legs"]] == [2, 1]
    assert a["n"] == 30 and a["dates"] == 5
    assert a["both"] == a["home"] == a["away"] == 15
    rows[0].update(status="no_player", actual=None)
    assert joint.freeze(rows, prior) == [a]
    assert joint.settle(a, rows, "2027-01-06T20:00:00Z") == "no_player"
    assert "actual" not in json.dumps(a)


def test_matching_uses_both_sides_same_support_and_nearest_role_before_scores():
    days = [_day(i) for i in range(6)]
    # Deeper home role ties the nearest cost. Lowest ID wins regardless of outcomes.
    days[0]["rows"].append(dict(days[0]["rows"][0], id=900, actual={"pts": 0}))
    days[1]["rows"][0]["avgMinutes"] = 36  # no qualifying home match
    days[2]["rows"][1]["pred"] = {"pts": 11.99}  # no qualifying away match
    days[3]["rows"][0].update(actual=None, status="no_player")
    days[4]["rows"][1].update(actual={"pts": 21}, pred={"pts": 20.5}, avgMinutes=35)
    days[5]["rows"][1].update(actual={"pts": 21}, pred={"pts": 20.6})
    # Both sides round 20.5 up. 20.4 rounds down.
    (record,) = joint.freeze(_day(6)["rows"][:2], days)
    assert (record["n"], record["both"], record["home"], record["away"]) == (33, 14, 15, 14)
    assert joint.supported(record)


def test_walk_forward_scored_on_same_dates_and_outcomes_with_cluster_uncertainty():
    days = [_day(i) for i in range(15)]
    # Five nights needed to build 30 earlier games. Remaining ten supply 60 tests.
    hist = joint.historical(list(reversed(days)))
    assert (hist["n"], hist["dates"], hist["games"]) == (60, 10, 90)
    assert hist["counts"] == {"sparse": 30}
    m = hist["metrics"]
    assert m["wins"] == 30 and m["observed"] == m["forecast"] == 0.5
    assert m["independent"] == 0.25 and m["reference"] == 0.3125
    assert m["brier"] == 0.25 and m["low"] == m["high"] == m["delta"] == -0.0625
    assert joint.historical(days[:9])["metrics"] is None
    assert joint.historical(days[:10])["metrics"]["low"] is None
    frozen = {d["date"]: (d["date"] + "T16:00:00Z", joint.freeze(d["rows"], days)) for d in days}
    assert joint.prospective(days, frozen) == hist
    # Once issued, later corrections cannot change frozen probabilities.
    days[0]["rows"][0]["actual"] = {"pts": 0}
    assert joint.prospective(days, frozen) == hist
    assert joint.historical(days) != hist


def test_prospective_never_replaces_an_unpublished_forecast():
    days = [_day(i) for i in range(6)]
    report = joint.prospective(days, {})
    assert report["n"] == 0 and report["metrics"] is None
    assert report["counts"] == {"unpublished": 36}
    record, rows, stamp = _archive()
    assert joint.settle(record, rows, stamp) == (0.5, 0.25, 1)
    rows[0]["actual"]["pts"] = 20
    assert joint.settle(record, rows, stamp) == (0.5, 0.25, 0)
    rows[0].update(status="missing_game", actual=None)
    assert joint.settle(record, rows, stamp) == "missing_game"
    assert joint.settle(record, rows[1:], stamp) == "mismatch"
    assert joint.settle(record, rows + rows, stamp) == "mismatch"
    assert joint.settle(dict(record, date="2027-01-07"), rows, stamp) == "mismatch"


@pytest.mark.parametrize(
    "change",
    [
        {"tip": "2027-01-06T20:00:00Z"},
        {"baseline": {"pts": 20.4}},
        {"pred": {"pts": 23}},
        {"generated": "2027-01-06T14:00:01Z"},
        {"qualified": False},
        {"preTip": False},
    ],
)
def test_changed_forecast_refused(change):
    record, rows, stamp = _archive()
    rows[0].update(change)
    assert joint.settle(record, rows, stamp) == "mismatch"


def test_timestamp_and_staleness_guards():
    record, rows, stamp = _archive()
    for invalid in [
        stamp.replace(tzinfo=None),
        None,
        stamp.replace(hour=13),
        stamp.replace(hour=23),
    ]:
        assert joint.settle(record, rows, invalid) == "late"
    for row, leg in zip(rows, record["legs"], strict=True):
        row["generated"] = leg["generated"] = (stamp - timedelta(hours=37)).isoformat()
    assert joint.settle(record, rows, stamp) == "late"
    rows[1]["tip"] = record["legs"][1]["tip"] = stamp.isoformat()
    for row, leg in zip(rows, record["legs"], strict=True):
        row["generated"] = leg["generated"] = (stamp - timedelta(hours=1)).isoformat()
    assert joint.settle(record, rows, stamp) == "late"


def test_coverage_support_and_duplicate_guards():
    record, rows, stamp = _archive(4)
    assert not joint.supported(record) and joint.settle(record, rows, stamp) == "sparse"
    assert not joint.supported(dict(record, n=60, dates=6, both=3))
    with pytest.raises(ValueError, match="Invalid"):
        joint.supported(dict(record, both=20))
    (blank,) = joint.freeze([rows[0]], [])
    assert joint.settle(blank, [rows[0]], stamp) == "no_pair"
    with pytest.raises(ValueError, match="Ambiguous"):
        joint.freeze(rows + rows, [])
    with pytest.raises(ValueError, match="Duplicate date"):
        joint.historical([_day(2), _day(2)])
    with pytest.raises(ValueError, match="Duplicate or misdated"):
        joint.prospective([_day(4)], {record["date"]: (stamp, [record, record])})
