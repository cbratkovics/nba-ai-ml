"""Optional manual DraftKings paper quotes for the two frozen points overs.

No bets or paid API calls. Each exact two-leg combination gets at most one price.
The public read model gets only counts and sufficiently large pooled summaries.
"""

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from huggingface_hub import CommitOperationAdd, snapshot_download

from nba import config
from nba.decisions import joint_evaluation as joint
from nba.ledger.rule import profit_units
from nba.lines.store import private_snapshot
from nba.storage import hf


def path_for(day, game):
    if date.fromisoformat(day).isoformat() != day or not re.fullmatch(
        r"[0-9]{10}|evt:[a-zA-Z0-9_-]{1,64}", game
    ):
        raise ValueError("Expected YYYY-MM-DD and a valid game id")
    return f"pair_quotes/v1/{day}/{game.replace(':', '-')}.json"


def _legs(record):
    return [f"{leg['id']}:{leg['line']}" for leg in record["legs"]]


def valid(record, issued, quote, committed):
    """The second clock is the server's last modification, checked again at settlement."""
    try:
        observed = datetime.fromisoformat(quote["observed"])
        price = quote["american"]
        return (
            quote["date"] == record["date"]
            and quote["game"] == record["game"]
            and quote["legs"] == _legs(record)
            and quote["market"] == "draftkings:player_points:over"
            and type(price) is int
            and 100 <= abs(price) <= 100000
            and joint.supported(record)
            and issued < observed <= committed
            and all(
                datetime.fromisoformat(leg["generated"]) <= issued
                and committed < datetime.fromisoformat(leg["tip"])
                and committed - datetime.fromisoformat(leg["generated"]) <= timedelta(hours=36)
                for leg in record["legs"]
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def save(api, record, issued, legs, american, observed):
    """Refuse user-entered prices until after publication, even on retry."""
    quote = dict(
        date=record["date"],
        game=record["game"],
        market="draftkings:player_points:over",
        legs=legs,
        american=american,
        observed=observed,
    )
    path = path_for(record["date"], record["game"])
    revision, files = private_snapshot(api)
    if path in files:
        raise ValueError("Price already recorded")
    if not valid(record, issued, quote, datetime.now(UTC)):
        raise ValueError("Check the issued legs, quote time, support, price and tipoff")
    api.create_commit(
        repo_id=config.HF_LINES_REPO,
        repo_type="dataset",
        parent_commit=revision,
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=json.dumps(quote).encode())
        ],
        commit_message="Record one pregame paper quote",
    )


def read(api, archives, snapshot=None):
    if not archives:
        return {}
    revision, files = snapshot or private_snapshot(api)
    paths = {
        path_for(day, r["game"]): (day, r["game"])
        for day, (_, pairs) in archives.items()
        for r in pairs
        if joint.supported(r)
    }
    wanted = sorted(files.intersection(paths))
    out = {}
    if not wanted:
        return out
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            config.HF_LINES_REPO,
            repo_type="dataset",
            revision=revision,
            allow_patterns=wanted,
            local_dir=tmp,
            token=config.hf_token(),
        )
        for start in range(0, len(wanted), 30):
            info = api.get_paths_info(
                config.HF_LINES_REPO,
                repo_type="dataset",
                revision=revision,
                paths=wanted[start : start + 30],
                expand=True,
            )
            for file in info:
                stamp = file.last_commit.date if file.last_commit else None
                try:
                    offer = json.loads((Path(tmp) / file.path).read_text())
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # Count a malformed manual record as invalid without leaking its content.
                    offer = None
                out[paths[file.path]] = (stamp, offer)
    if len(out) != len(wanted):
        raise ValueError("Incomplete private quote history")
    return out


def evaluate(days, archives, prices):
    """One paper unit for each observed offer, conditional on two appearances."""
    rows = defaultdict(list)
    for day in days:
        for row in day["rows"]:
            rows[day["date"], row["game"]].append(row)
    counts, dates = Counter(), set()
    n = wins = 0
    units = 0.0
    for day, (issued, records) in sorted(archives.items()):
        for record in records:
            if not joint.supported(record):
                continue
            key = day, record["game"]
            if key not in prices:
                counts["unquoted"] += 1
                continue
            stamp, quote = prices[key]
            if record["date"] != day or not valid(record, issued, quote, stamp):
                counts["invalid"] += 1
                continue
            outcome = joint.settle(record, rows[key], issued)
            if isinstance(outcome, str):
                counts[outcome] += 1
                continue
            dates.add(day)
            n += 1
            wins += outcome[2]
            units += profit_units("won" if outcome[2] else "lost", quote["american"], 1)
    metrics = None
    if n >= joint.MIN_GAMES and len(dates) >= joint.MIN_DATES:
        metrics = dict(wins=wins, units=round(units, 2), roi=round(units / n, 4))
    return dict(n=n, dates=len(dates), counts=dict(counts), metrics=metrics)


def main():
    from nba.decisions.publish_lab import read_archives

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", type=date.fromisoformat)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    record = commands.add_parser("record")
    record.add_argument("--game", required=True)
    record.add_argument("--legs", nargs=2, required=True, metavar="PLAYER_ID:LINE")
    record.add_argument("--american", type=int, required=True)
    record.add_argument("--observed", required=True, help="ISO timestamp with UTC offset")
    args = parser.parse_args()
    api = hf._api(require_token=args.action == "record")
    day = args.date.isoformat()
    revision = api.dataset_info(config.HF_DATASET_REPO).sha
    if not revision:
        raise ValueError("Unpinned archive")
    pairs = {}
    with tempfile.TemporaryDirectory() as tmp:
        archives = read_archives(api, Path(tmp), revision, [day], pairs)
    if day not in pairs:
        parser.error("No frozen pair archive on that date")
    issued, records = pairs[day]
    names = {p["id"]: p["name"] for p in archives[day][1]}
    eligible = {r["game"]: r for r in records if joint.supported(r)}
    if args.action == "list":
        print(f"Issued {issued.isoformat()} | DraftKings points overs | home then away")
        for game, r in eligible.items():
            print(game, r["legs"][0]["tip"], *(names[x["id"]] for x in r["legs"]), *_legs(r))
    elif args.game in eligible:
        save(api, eligible[args.game], issued, args.legs, args.american, args.observed)
    else:
        parser.error("No supported pair for this game")


if __name__ == "__main__":
    main()
