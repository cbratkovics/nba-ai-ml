"""Private settlement of one exact pregame ticket. No external writes."""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from nba import config
from nba.lines import pair_quotes as pq


def example(day="2027-01-01", i=0):
    game = f"{i:010d}"
    legs = [
        dict(
            id=j,
            team=t,
            opponent=o,
            generated=day + "T15:00:00Z",
            tip=day + "T21:00:00Z",
            avg=25,
            baseline=17,
            pred=18,
            line=17.5,
        )
        for j, t, o in [(1, "ATL", "BOS"), (2, "BOS", "ATL")]
    ]
    record = dict(date=day, game=game, legs=legs, n=30, dates=5, both=10, home=16, away=14)
    issued = datetime.fromisoformat(day + "T16:00:00Z")
    stamp = datetime.fromisoformat(day + "T18:00:00Z")
    quote = dict(
        date=day,
        game=game,
        legs=["1:17.5", "2:17.5"],
        observed=day + "T17:00:00Z",
        market="draftkings:player_points:over",
        american=200,
    )
    rows = [
        dict(
            leg,
            game=game,
            home=leg["id"] == 1,
            qualified=True,
            avgMinutes=25,
            pred={"pts": 18},
            baseline={"pts": 17},
            actual={"pts": 20 if i % 2 else 15},
            status="scored",
        )
        for leg in legs
    ]
    return record, issued, quote, stamp, rows


@pytest.mark.parametrize(
    "patch",
    [
        {"american": -99},
        {"american": 101.1},
        {"american": True},
        {"observed": "2027-01-01T16:00:00Z"},
        {"observed": "2027-01-01T19:00:00Z"},
        {"observed": "2027-01-01T17:00:00"},
        {"market": "different"},
        {"game": "wrong"},
        {"date": "2027-01-02"},
        {"legs": ["2:17.5", "1:17.5"]},
        {"legs": ["1:17.5", "2:18.5"]},
    ],
)
def test_only_exact_timed_offers(patch):
    record, issued, quote, stamp, _ = example()
    assert pq.valid(record, issued, quote, stamp)
    assert not pq.valid(record, issued, quote | patch, stamp)
    assert not pq.valid(record, issued, quote, stamp.replace(hour=21))
    assert not pq.valid(record, issued, quote, None)


def test_paper_returns_are_pooled_and_require_two_players():
    history, archives, prices = [], {}, {}
    for d in range(1, 6):
        day = f"2027-01-0{d}"
        rows, records = [], []
        for i in range(6):
            record, issued, quote, stamp, results = example(day, 6 * d + i)
            records.append(record)
            prices[day, record["game"]] = stamp, quote
            rows.extend(results)
        history.append(dict(date=day, rows=rows))
        archives[day] = issued, records
    report = pq.evaluate(history, archives, prices)
    assert report["metrics"] == {"wins": 15, "roi": 0.5, "units": 15}
    assert "american" not in json.dumps(report)
    rows[0].update(status="no_player", actual=None)
    rows[2].update(status="missing_game", actual=None)
    prices.pop((day, records[-1]["game"]))
    quote = prices[day, records[-2]["game"]][1]
    quote["american"] = 0
    report = pq.evaluate(history, archives, prices)
    assert report["counts"] == {"missing_game": 1, "no_player": 1, "unquoted": 1, "invalid": 1}
    assert report["n"] == 26 and report["metrics"] is None


def test_write_once_private_pinned_and_read_by_commit(monkeypatch):
    record, issued, quote, stamp, _ = example()
    api = Mock()
    info = Obj(private=False, sha="base", siblings=[])
    api.dataset_info.return_value = info
    fixed = Mock()
    fixed.now.return_value = stamp
    fixed.fromisoformat = datetime.fromisoformat
    monkeypatch.setattr(pq, "datetime", fixed)

    def save():
        pq.save(api, record, issued, quote["legs"], quote["american"], quote["observed"])

    with pytest.raises(ValueError, match="private"):
        save()
    api.create_commit.assert_not_called()
    info.private = True
    save()
    fixed.now.assert_called_with(UTC)
    kwargs = api.create_commit.call_args.kwargs
    assert kwargs["repo_id"] == config.HF_LINES_REPO and kwargs["parent_commit"] == "base"
    (op,) = kwargs["operations"]
    path = op.path_in_repo
    assert path == "pair_quotes/v1/2027-01-01/0000000000.json"
    assert json.loads(op.path_or_fileobj) == quote
    info.siblings.append(Obj(rfilename=path))
    with pytest.raises(ValueError, match="already"):
        save()
    api.create_commit.assert_called_once()

    def download(repo, **kwargs):
        assert repo == config.HF_LINES_REPO and kwargs["revision"] == "base"
        assert kwargs["allow_patterns"] == [path]
        f = Path(kwargs["local_dir"]) / path
        f.parent.mkdir(parents=True)
        f.write_bytes(op.path_or_fileobj)

    monkeypatch.setattr(pq, "snapshot_download", download)
    api.get_paths_info.return_value = [Obj(path=path, last_commit=Obj(date=stamp))]
    assert pq.read(api, {quote["date"]: (issued, [record])}) == {
        (quote["date"], record["game"]): (stamp, quote)
    }
    op.path_or_fileobj = b"malformed"
    assert pq.read(api, {quote["date"]: (issued, [record])}) == {
        (quote["date"], record["game"]): (stamp, None)
    }
    assert pq.read(None, {}) == {}


def test_price_paths_support_provisional_games_without_allowing_paths():
    assert pq.path_for("2027-01-01", "evt:abc123").endswith("/evt-abc123.json")
    for game in ["../game", "evt:../abc", "evt:*", "123"]:
        with pytest.raises(ValueError):
            pq.path_for("2027-01-01", game)
