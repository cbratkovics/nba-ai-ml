"""Retrospective diagnostics and a separate, prospective, pre-capture probability test."""

import json
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from math import ceil, floor, isfinite
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

from nba import config
from nba.decisions.slate_lab import HISTORY, TARGETS, distribution, profile
from nba.ledger.rule import implied_probability
from nba.lines.schedule import EASTERN, PROVISIONAL_PREFIX
from nba.lines.store import private_snapshot


def _aware(value):
    """Require an explicit offset on every clock used to establish ordering."""
    try:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        if (
            isinstance(stamp, datetime)
            and stamp.tzinfo is not None
            and stamp.utcoffset() is not None
        ):
            return stamp.astimezone(UTC)
    except (OverflowError, TypeError, ValueError):
        pass
    return None


def coverage(api, days, archives, snapshot=None):
    """Count distinct scored dates, archived dates and API capture dates independently.

    The capture job writes its actual start time before fetching. A completed
    record must also confirm a successful API call that produced lines. This
    measures capture coverage, not whether any price was eligible for scoring.
    The schedule is only a reference for the signed offset of the latest start.
    """
    dates = {d["date"] for d in days}
    if len(dates) > HISTORY or any(date.fromisoformat(d).isoformat() != d for d in dates):
        raise ValueError("Expected a bounded window of scored dates")
    summary = dict(
        dates=len(dates),
        archived=len(dates.intersection(archives)),
        captures=0,
        latestDate=None,
        latestAt=None,
        afterScheduleMinutes=None,
    )
    if not dates:
        return summary
    revision, available = snapshot or private_snapshot(api)
    paths = {d: f"{config.CAPTURES_DIR}/{d}.json" for d in sorted(dates)}
    wanted = {d: path for d, path in paths.items() if path in available}
    if not wanted:
        return summary
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            config.HF_LINES_REPO,
            repo_type="dataset",
            revision=revision,
            allow_patterns=list(wanted.values()),
            local_dir=tmp,
            token=config.hf_token(),
        )
        for day, path in wanted.items():
            record = json.loads((Path(tmp) / path).read_text())
            stamp = _aware(record.get("snapshot_at_utc"))
            if (
                record.get("date") != day
                or record.get("status") != "captured"
                or record.get("trigger") not in ("schedule", "dispatch")
                or any(
                    type(record.get(k)) is not int or record[k] < 1
                    for k in ("n_calls_ok", "n_lines")
                )
                or stamp is None
                or stamp.astimezone(EASTERN).date().isoformat() != day
            ):
                continue
            scheduled = datetime.fromisoformat(f"{day}T{config.CAPTURE_SNAPSHOT_UTC}+00:00")
            summary.update(
                captures=summary["captures"] + 1,
                latestDate=day,
                latestAt=stamp.isoformat(),
                afterScheduleMinutes=(stamp - scheduled) // timedelta(minutes=1),
            )
    return summary


def over(hist, line):
    """Same sparse-tail and push treatment as frontend/lib/legs.ts."""
    low = sum(hist[: ceil(line)])
    high = sum(hist[int(line) + 1 :])
    if min(low, high) < 5 or sum(hist) < 100:
        return None
    return high / (low + high)


def report(events):
    """Each event is (model probability, observed over, benchmark probability)."""
    bins = []
    for i in range(5):
        group = [(p, y) for p, y, _ in events if min(4, int(p * 5)) == i]
        if group:
            n = len(group)
            bins.append(
                dict(
                    start=i * 20,
                    n=n,
                    forecast=sum(p for p, y in group) / n,
                    observed=sum(y for p, y in group) / n,
                )
            )
    n = len(events)
    return dict(
        n=n,
        bins=bins,
        brier=sum((p - y) ** 2 for p, y, _ in events) / n if n else None,
        reference=sum((b - y) ** 2 for _, y, b in events) / n if n else None,
    )


def diagnostics(days, pools):
    """A fixed half-line per player and target. These are not captured prices."""
    events = {t: [] for t in TARGETS}
    for day in days:
        for row in day["rows"]:
            if not row["qualified"] or not row["baseline"] or not row["actual"]:
                continue
            hists = distribution(row["pred"], row["avgMinutes"], pools)
            for t in TARGETS:
                line = floor(row["baseline"][t]) + 0.5
                p = over(hists[t], line)
                if p is not None:
                    events[t].append((p, int(row["actual"][t] > line), 0.5))
    return {t: report(events[t]) for t in TARGETS}


def _verified_clocks(player, stamp, row, quote):
    """Check both tip times, forecast issue time and the archive server clock."""
    generated = _aware(player.get("generated"))
    issued = _aware(stamp)
    snap = _aware(quote.snapshot_at_utc)
    tip = _aware(quote.commence_time_utc)
    scheduled = _aware(player.get("tip"))
    update = _aware(quote.line_last_update_utc)
    if None in (generated, issued, snap, tip, scheduled, update):
        return False
    return (
        _aware(row.get("generated")) == generated
        and _aware(row.get("tip")) == scheduled
        and tip.astimezone(EASTERN).date().isoformat() == player["date"]
        and scheduled.astimezone(EASTERN).date().isoformat() == player["date"]
        and generated <= issued < snap < min(tip, scheduled)
        and update <= snap
        # Apply the same forecast age limit as the live comparison at capture time.
        and snap - generated <= timedelta(hours=36)
    )


def _matches(player, quote):
    if any(
        pd.isna(x) for x in (quote.player_id, quote.home_team, quote.away_team, quote.match_method)
    ):
        return False
    if player["game"].startswith(PROVISIONAL_PREFIX):
        if player["game"] != f"{PROVISIONAL_PREFIX}{getattr(quote, 'event_id', None)}":
            return False
    home, away = (
        (player["team"], player["opponent"])
        if player["home"]
        else (player["opponent"], player["team"])
    )
    return (
        quote.player_id == player["id"]
        and str(quote.game_date) == player["date"]
        and (home, away) == (quote.home_team, quote.away_team)
        and quote.match_method in ("team", "alias", "league")
        and (
            quote.match_method == "league" if pd.isna(quote.team) else quote.team == player["team"]
        )
    )


def _event(player, stamp, row, quote):
    if (
        not player["qualified"]
        or player["hist"] is None
        or not row
        or not row.get("preTip")
        or not row.get("qualified")
        or any(row.get(k) != player[k] for k in ("id", "game", "team", "opponent", "home", "pred"))
        or not _matches(player, quote)
        or not _verified_clocks(player, stamp, row, quote)
    ):
        return "excluded"
    if row["status"] != "scored":
        return row["status"]
    line = quote.line
    prices = (quote.over_price, quote.under_price)
    if (
        pd.isna(line)
        or not isfinite(line)
        or line <= 0
        or line * 2 % 1
        or any(pd.isna(x) or not isfinite(x) or abs(x) < 100 or x % 1 for x in prices)
    ):
        return "excluded"
    a, b = map(implied_probability, prices)
    if a + b < 1 - 1e-12:
        return "excluded"
    if row["actual"]["pts"] == line:
        return "push"
    probability = over(player["hist"]["pts"], line)
    if probability is None:
        return "sparse"
    return probability, int(row["actual"]["pts"] > line), a / (a + b)


def prospective(days, archives, lines):
    """Only score actual API points lines paired with an earlier Hub archive.

    The public output is one rolling aggregate. Never return the input quotes.
    """
    counts = Counter()
    events = []
    dates = set()
    for day in days:
        date = day["date"]
        if date not in archives or date not in lines:
            continue
        stamp, players = archives[date]
        frozen = {p["id"]: p for p in players}
        observed = {r["id"]: r for r in day["rows"]}
        quotes = lines[date]
        source = quotes[
            (quotes.source == "api")
            & (quotes.book == "draftkings")
            & (quotes.market == "player_points")
            & (quotes.game_date.astype(str) == date)
        ]
        for pid, group in source.groupby("player_id", dropna=False):
            if len(group) != 1 or pid not in frozen:
                counts["excluded"] += len(group)
                continue
            event = _event(frozen[pid], stamp, observed.get(pid), next(group.itertuples()))
            if isinstance(event, str):
                counts[event] += 1
            else:
                events.append(event)
                dates.add(date)
    # Publish rounded summaries only, withholding small reliability bins.
    metrics = None
    if len(events) >= 30:
        metrics = report(events)
        for key in ("brier", "reference"):
            metrics[key] = round(metrics[key], 3)
        metrics["bins"] = [b for b in metrics["bins"] if b["n"] >= 10]
    return dict(n=len(events), dates=len(dates), counts=dict(counts), metrics=metrics)


def role_check(days):
    """Cold start at the window boundary. Only the next date can use today's results."""
    previous = defaultdict(list)
    total = appeared = 0
    presence = []
    minutes = []
    for day in days:
        known = [r for r in day["rows"] if r["preTip"] and r["status"] != "missing_game"]
        for r in known:
            if not r["qualified"] or total < 100:
                continue
            # Only the profile fields are needed, not a replay distribution.
            estimate = profile(r, previous[r["id"]], (total, appeared), None)
            presence.append(
                (estimate["availability"], int(r["actual"] is not None), appeared / total)
            )
            if r["actual"] is not None:
                minutes.append(
                    (
                        abs(r["minutes"] - estimate["expectedMinutes"]),
                        abs(r["minutes"] - r["avgMinutes"]),
                    )
                )
        for r in known:
            previous[r["id"]].append(r)
            if r["qualified"]:
                total += 1
                appeared += int(r["actual"] is not None)
    return dict(
        presence=report(presence),
        n=len(minutes),
        mae=sum(x for x, y in minutes) / len(minutes) if minutes else None,
        baseline=sum(y for x, y in minutes) / len(minutes) if minutes else None,
    )
