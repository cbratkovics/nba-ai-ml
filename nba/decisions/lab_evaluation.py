"""Retrospective diagnostics and a separate, prospective, pre-capture probability test."""

from collections import Counter, defaultdict
from math import ceil, floor, isfinite

import pandas as pd

from nba.decisions.slate_lab import TARGETS, distribution, profile
from nba.ledger.rule import implied_probability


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


def _event(player, stamp, row, quote):
    # Use both clocks, rejecting same-second captures and ambiguous matchups.
    home, away = (
        (player["team"], player["opponent"])
        if player["home"]
        else (player["opponent"], player["team"])
    )
    snap = pd.to_datetime(quote.snapshot_at_utc, utc=True, errors="coerce")
    tip = pd.to_datetime(quote.commence_time_utc, utc=True, errors="coerce")
    update = pd.to_datetime(quote.line_last_update_utc, utc=True, errors="coerce")
    if (
        not player["qualified"]
        or player["hist"] is None
        or (home, away) != (quote.home_team, quote.away_team)
        or quote.match_method not in ("team", "alias", "league")
        or (pd.notna(quote.team) and quote.team != player["team"])
        or not (pd.Timestamp(player["generated"]) <= stamp < snap < tip)
        or not snap < pd.Timestamp(player["tip"])
        or not update <= snap
        or not row
        or row["game"] != player["game"]
        or row["team"] != player["team"]
        or row["pred"] != player["pred"]
        or row["tip"] != player["tip"]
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
    if row["actual"]["pts"] == line:
        return "push"
    probability = over(player["hist"]["pts"], line)
    if probability is None:
        return "sparse"
    a, b = map(implied_probability, prices)
    return probability, int(row["actual"]["pts"] > line), a / (a + b)


def prospective(days, archives, lines):
    """Only score actual API points lines paired with an earlier Hub archive.

    The public output is one rolling aggregate. Never return the input quotes.
    """
    counts = Counter()
    events = []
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
    # Publish rounded summaries only, withholding small reliability bins.
    metrics = None
    if len(events) >= 30:
        metrics = report(events)
        for key in ("brier", "reference"):
            metrics[key] = round(metrics[key], 3)
        metrics["bins"] = [b for b in metrics["bins"] if b["n"] >= 10]
    return dict(n=len(events), counts=dict(counts), metrics=metrics)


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
