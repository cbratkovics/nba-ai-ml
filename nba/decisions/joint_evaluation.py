"""Check one fixed two-leg scenario per game, using only earlier nights as examples.

Both teams' highest qualified points forecasts must beat floor(last-10 mean) + 0.5.
No sportsbook lines, prices, or user entries participate in this experiment. Each
prediction uses the same historical games for the paired and independent methods.
"""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from math import floor, isfinite

import numpy as np

MIN_GAMES = 30
MIN_DATES = 5
MIN_TAIL = 5


def _games(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["game"]].append(row)
    for group in grouped.values():
        if len({r["id"] for r in group}) != len(group):
            raise ValueError("Ambiguous player in same-game evaluation")
    return grouped


def _ordered(days):
    if len({d["date"] for d in days}) != len(days):
        raise ValueError("Duplicate date in same-game evaluation")
    seen = set()
    for day in sorted(days, key=lambda d: d["date"]):
        groups = _games(day["rows"])
        if seen.intersection(groups):
            raise ValueError("A game appears on more than one date")
        seen.update(groups)
        yield day["date"], groups


def _leaders(group):
    """Choose before inspecting any outcomes. Never substitute for a missing player."""
    pair = []
    for home in (True, False):
        eligible = [r for r in group if r["home"] == home and r["qualified"]]
        if not eligible:
            return []
        player = min(eligible, key=lambda r: (-r["pred"]["pts"], r["id"]))
        if not player.get("baseline") or not player["tip"] or not player.get("preTip", True):
            return []
        pair.append(
            dict(
                id=player["id"],
                team=player["team"],
                opponent=player["opponent"],
                tip=player["tip"],
                generated=player.get("generated"),
                pred=player["pred"]["pts"],
                avg=player["avgMinutes"],
                baseline=player["baseline"]["pts"],
                line=floor(player["baseline"]["pts"]) + 0.5,
            )
        )
    if pair[0]["team"] != pair[1]["opponent"] or pair[1]["team"] != pair[0]["opponent"]:
        raise ValueError("Inconsistent opponent in same-game evaluation")
    return pair


def _roles(groups):
    # Opposite sides have disjoint candidate sets, so minimizing cost separately
    # on each side is exactly the two-opponent case of frontend/lib/legs.ts.
    for group in groups.values():
        sides = ([], [])
        for r in group:
            if r["qualified"] and r.get("preTip", True) and r["status"] == "scored" and r["actual"]:
                sides[0 if r["home"] else 1].append(r)
        if all(sides):
            yield sides


def _hit(leg, candidates):
    best = None
    for row in candidates:
        minutes = abs(row["avgMinutes"] - leg["avg"]) / 5
        points = abs(row["pred"]["pts"] - leg["pred"]) / 8
        if max(minutes, points) > 1:
            continue
        key = (minutes + points, row["id"])
        if best is None or key < best[0]:
            best = (key, row)
    if best is None:
        return None
    row = best[1]
    scenario = leg["pred"] + (row["actual"]["pts"] - row["pred"]["pts"])
    # Positive half lines make zero clipping irrelevant. JS rounds half up.
    return floor(scenario + 0.5) > leg["line"]


def _scenario(date, game, group, history):
    legs = _leaders(group)
    record = dict(date=date, game=game, legs=legs)
    if not legs:
        return record
    n = both = home = away = 0
    dates = set()
    for night, games in history:
        for left, right in games:
            a, b = _hit(legs[0], left), _hit(legs[1], right)
            if a is None or b is None:
                continue
            n += 1
            home += a
            away += b
            both += a and b
            dates.add(night)
    return dict(**record, n=n, dates=len(dates), both=both, home=home, away=away)


def freeze(players, days):
    """Freeze sample counts for a single slate, including unsupported games."""
    if not players:
        return []
    dates = {p["date"] for p in players}
    if len(dates) != 1:
        raise ValueError("Expected a single slate")
    date = dates.pop()
    prior = [day for day in days if day["date"] < date]
    current = _games(players)
    history = []
    for d, groups in _ordered(prior):
        if set(current).intersection(groups):
            raise ValueError("Upcoming game found in prior history")
        history.append((d, list(_roles(groups))))
    return [_scenario(date, g, group, history) for g, group in current.items()]


def _aware(value):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    return value if isinstance(value, datetime) and value.utcoffset() is not None else None


def _in_time(stamp, legs):
    stamp = _aware(stamp)
    for leg in legs:
        generated, tip = _aware(leg["generated"]), _aware(leg["tip"])
        if not (
            stamp
            and generated
            and tip
            and generated <= stamp < tip
            and stamp - generated <= timedelta(hours=36)
        ):
            return False
    return True


def supported(record):
    """A qualifying game has adequate two-sided support in matched prior games."""
    if len(record["legs"]) != 2:
        return False
    n, dates, both, a, b = (record[k] for k in ("n", "dates", "both", "home", "away"))
    if not (
        all(type(x) is int for x in (n, dates, both, a, b))
        and 0 <= dates <= n
        and 0 <= both <= min(a, b)
        and a + b - both <= n
    ):
        raise ValueError("Invalid same-game probability counts")
    return n >= MIN_GAMES and dates >= MIN_DATES and min(both, n - both) >= MIN_TAIL


def _score(record, group):
    legs = record["legs"]
    if not legs:
        return "no_pair"
    if not supported(record):
        return "sparse"
    n, both, a, b = (record[k] for k in ("n", "both", "home", "away"))
    lookup = {r["id"]: r for r in group}
    rows = [lookup[leg["id"]] for leg in legs]
    if any(r["status"] == "missing_game" for r in rows):
        return "missing_game"
    if any(r["status"] == "no_player" for r in rows):
        return "no_player"
    if any(
        r["status"] != "scored" or not r["actual"] or not isfinite(r["actual"]["pts"]) for r in rows
    ):
        return "mismatch"
    hit = all(row["actual"]["pts"] > leg["line"] for leg, row in zip(legs, rows, strict=True))
    return both / n, (a / n) * (b / n), int(hit)


def settle(record, group, stamp):
    """Score a frozen pair after checking the roster, forecast identity and Hub clock.

    Pass only this game's result rows. Returns a reason string or
    (paired probability, independent probability, observed double-over flag).
    """
    if not group or any(
        r["game"] != record["game"] or r.get("date", record["date"]) != record["date"]
        for r in group
    ):
        return "mismatch"
    if len({r["id"] for r in group}) != len(group):
        return "mismatch"
    pair = _leaders(group)
    if pair != record["legs"]:
        return "mismatch"
    if pair and not _in_time(stamp, pair):
        return "late"
    return _score(record, group)


def _report(events, counts):
    n = len(events)
    dates = len({d for d, *_ in events})
    result = dict(
        games=n + sum(counts.values()), n=n, dates=dates, counts=dict(counts), metrics=None
    )
    if n < MIN_GAMES or dates < MIN_DATES:
        return result
    paired = independent = forecast = reference = wins = 0
    clusters = defaultdict(lambda: [0.0, 0])
    for day, p, q, y in events:
        forecast += p
        reference += q
        wins += y
        x, z = (p - y) ** 2, (q - y) ** 2
        paired += x
        independent += z
        clusters[day][0] += x - z
        clusters[day][1] += 1
    low = high = None
    if dates >= 10:
        # Keep games within dates and both methods together. Weight games equally,
        # including in each resample. Overlapping training windows remain a limitation.
        values = np.asarray(list(clusters.values()))
        indices = np.random.default_rng(42).integers(dates, size=(2000, dates))
        sums = values[indices].sum(axis=1)
        low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]).tolist()
    result["metrics"] = dict(
        wins=wins,
        observed=wins / n,
        forecast=forecast / n,
        independent=reference / n,
        brier=paired / n,
        reference=independent / n,
        delta=(paired - independent) / n,
        low=low,
        high=high,
    )
    return result


def historical(days):
    """Cold-start walk-forward check using corrected history in the displayed window."""
    events, history, counts = [], [], Counter()
    for date, groups in _ordered(days):
        for game, group in sorted(groups.items()):
            event = _score(_scenario(date, game, group, history), group)
            if isinstance(event, str):
                counts[event] += 1
            else:
                events.append((date, *event))
        history.append((date, list(_roles(groups))))
    return _report(events, counts)


def prospective(days, records):
    """Use frozen counts only. An archive must precede both tips and match the roster."""
    events, counts = [], Counter()
    for date, groups in _ordered(days):
        stamp, data = records.get(date, (None, []))
        frozen = {r["game"]: r for r in data}
        if len(frozen) != len(data) or any(r["date"] != date for r in data):
            raise ValueError("Duplicate or misdated same-game archive")
        for game in sorted(set(groups) | set(frozen)):
            record = frozen.get(game)
            group = groups.get(game)
            event = settle(record, group, stamp) if record else "unpublished"
            if isinstance(event, str):
                counts[event] += 1
            else:
                events.append((date, *event))
    return _report(events, counts)
