"""
Data-quality report for the StatsBomb event datasets (Phase A, added 2026-12-14).

    python -m src.data.data_quality                                  # the four 2015/16 leagues
    python -m src.data.data_quality --datasets epl_2015_16 laliga_2015_16

Every check either compares two independent records of the same fact (goals counted from the
event stream vs the official score in StatsBomb's match file; matches listed vs matches
downloaded vs matches processed) or tests a rule the data must obey (never more than eleven
players of one team on the pitch, a double round-robin season). Failures are reported, never
hidden: a check that does not pass is listed with the matches it concerns.

Outputs
    artifacts/data_quality/report.json   machine-readable results
    docs/DATA_QUALITY.md                  the same results as tables (generated, do not edit)

These are data checks, not model results.
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import permutations

import pandas as pd

from src.config import BIG_LEAGUES_2015_16, DATASETS, PROJECT_ROOT, RAW_DIR, dataset_dirs

REPORT_JSON = PROJECT_ROOT / "artifacts" / "data_quality" / "report.json"
REPORT_MD = PROJECT_ROOT / "docs" / "DATA_QUALITY.md"
LEAGUE_PERIODS = {1, 2}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_core.py)
# ---------------------------------------------------------------------------

def goals_from_events(events):
    """Goals per team from the event stream: shots with outcome Goal plus 'Own Goal For' events.
    Penalty shoot-outs (period 5) are not goals of the match."""
    goals = Counter()
    for e in events:
        if e.get("period") == 5:
            continue
        name = e["type"]["name"]
        if name == "Shot" and (e.get("shot", {}).get("outcome") or {}).get("name") == "Goal":
            goals[e["team"]["name"]] += 1
        elif name == "Own Goal For":
            goals[e["team"]["name"]] += 1
    return goals


def max_on_pitch(stints):
    """Largest number of simultaneous stints, given (start, end) pairs. An exit at minute t is
    processed before an entry at t, so a substitution never counts as twelve players."""
    points = sorted([(s, 1) for s, _ in stints] + [(e, -1) for _, e in stints], key=lambda p: (p[0], p[1]))
    best = cur = 0
    for _, step in points:
        cur += step
        best = max(best, cur)
    return best


def missing_fixtures(matches):
    """Ordered (home, away) pairs of a double round-robin that are absent, and pairs seen twice."""
    teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
    seen = Counter(zip(matches["home_team"], matches["away_team"]))
    missing = [p for p in permutations(teams, 2) if p not in seen]
    duplicated = [p for p, n in seen.items() if n > 1]
    return teams, missing, duplicated


# ---------------------------------------------------------------------------
# Raw JSON pass (one worker process per match)
# ---------------------------------------------------------------------------

def _raw_match(match):
    from src.data.statsbomb_open import canonical_team_names
    match_id = match["match_id"]
    out = {"match_id": match_id, "has_events": False, "has_lineups": False}
    ev_path, lu_path = RAW_DIR / "events" / f"{match_id}.json", RAW_DIR / "lineups" / f"{match_id}.json"
    if lu_path.exists():
        with open(lu_path, "r", encoding="utf-8") as f:
            lineups = json.load(f)
        out.update(has_lineups=True, lineup_teams=len(lineups))
    if not ev_path.exists():
        return out
    with open(ev_path, "r", encoding="utf-8") as f:
        events = json.load(f)
    canonical_team_names(match, events)
    ids = [e["id"] for e in events]
    xi = [e for e in events if e["type"]["name"] == "Starting XI"]
    out.update(
        has_events=True,
        n_events=len(events),
        duplicate_ids=len(ids) - len(set(ids)),
        periods=sorted({e.get("period") for e in events}),
        starting_xi_events=len(xi),
        starting_xi_sizes=sorted(len((e.get("tactics") or {}).get("lineup", [])) for e in xi),
        goals=dict(goals_from_events(events)),
    )
    return out


def raw_checks(match_list, workers=6):
    ids = [m["match_id"] for m in match_list]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_raw_match, match_list, chunksize=8))
    by_id = {r["match_id"]: r for r in rows}

    no_events = [i for i in ids if not by_id[i]["has_events"]]
    no_lineups = [i for i in ids if not by_id[i]["has_lineups"] or by_id[i].get("lineup_teams") != 2]
    ok = [by_id[i] for i in ids if by_id[i]["has_events"]]
    dup = [r["match_id"] for r in ok if r["duplicate_ids"]]
    odd_periods = [r["match_id"] for r in ok if not set(r["periods"]) <= LEAGUE_PERIODS | {None}]
    bad_xi = [r["match_id"] for r in ok if r["starting_xi_events"] != 2 or r["starting_xi_sizes"] != [11, 11]]
    score_mismatch = []
    for m in match_list:
        r = by_id[m["match_id"]]
        if not r["has_events"]:
            continue
        g = r["goals"]
        home, away = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
        if (g.get(home, 0), g.get(away, 0)) != (m.get("home_score"), m.get("away_score")):
            score_mismatch.append({"match_id": m["match_id"], "official": f"{m.get('home_score')}-{m.get('away_score')}",
                                   "from_events": f"{g.get(home, 0)}-{g.get(away, 0)}", "home": home, "away": away})
    n_events = sum(r["n_events"] for r in ok)
    return {
        "events_total": n_events,
        "goals_total": sum(sum(r["goals"].values()) for r in ok),
        "checks": [
            _check("Matches with downloaded events", len(ok), len(ids), detail=no_events),
            _check("Matches with lineups for both teams", len(ids) - len(no_lineups), len(ids), detail=no_lineups),
            _check("Duplicate event IDs", sum(r["duplicate_ids"] for r in ok), 0, detail=dup),
            _check("Matches with periods other than the two halves", len(odd_periods), 0, detail=odd_periods),
            _check("Matches without exactly two Starting XI events of 11 players", len(bad_xi), 0, detail=bad_xi),
            _check("Matches whose event goals differ from the official score", len(score_mismatch), 0,
                   detail=score_mismatch),
        ],
    }


# ---------------------------------------------------------------------------
# Processed tables
# ---------------------------------------------------------------------------

def _check(name, value, expected, detail=None, kind="equal"):
    if kind == "equal":
        status = "pass" if value == expected else "fail"
    elif kind == "max":
        status = "pass" if value <= expected else "fail"
    else:
        status = "info"
    out = {"check": name, "value": value, "expected": expected, "status": status}
    if detail:
        out["detail"] = detail[:25]
        out["detail_count"] = len(detail)
    return out


def processed_checks(name):
    proc = dataset_dirs(name)[0]
    read = lambda t: pd.read_csv(proc / t, low_memory=False)  # noqa: E731
    matches, apps, forms = read("matches.csv"), read("appearances.csv"), read("formations.csv")
    passes, shots, tstats = read("passes.csv"), read("shots.csv"), read("team_match_stats.csv")
    n = len(matches)
    checks = []

    teams, missing, duplicated = missing_fixtures(matches)
    per_team = Counter(list(matches["home_team"]) + list(matches["away_team"]))
    expected_per_team = 2 * (len(teams) - 1)
    short = sorted(f"{t} ({c})" for t, c in per_team.items() if c != expected_per_team)
    checks += [
        _check("Teams", len(teams), 20),
        _check("Double round-robin fixtures missing", len(missing), 0, detail=[f"{h} v {a}" for h, a in missing]),
        _check("Fixtures appearing twice", len(duplicated), 0, detail=[f"{h} v {a}" for h, a in duplicated]),
        _check(f"Teams without {expected_per_team} matches", len(short), 0, detail=short),
        _check("Duplicate match IDs", int(matches["match_id"].duplicated().sum()), 0),
    ]

    starters = apps[apps["start"] < 0.01].groupby(["match_id", "team"])["player_id"].nunique()
    bad_start = [f"{m} {t} ({k})" for (m, t), k in starters.items() if k != 11]
    team_matches = set(zip(matches["match_id"], matches["home_team"])) | set(zip(matches["match_id"], matches["away_team"]))
    no_apps = team_matches - set(starters.index)
    crowd = []
    for (m, t), g in apps.groupby(["match_id", "team"]):
        k = max_on_pitch(list(zip(g["start"], g["end"])))
        if k > 11:
            back = g[g["start_reason"] == "Player On"]
            who = ", ".join(f"{p} back on at {s:.1f}'" for p, s in zip(back["player"], back["start"]))
            crowd.append(f"{m} {t}: {k} on the pitch" + (f" ({who})" if who else ""))
    too_long = apps[apps["end"] > apps["match_minutes"] + 0.01]
    per_player = apps.groupby(["match_id", "player_id"])["minutes"].sum()
    over = per_player[per_player > apps.groupby("match_id")["match_minutes"].max().reindex(
        per_player.index.get_level_values(0)).to_numpy() + 0.01]
    names = apps.groupby("player_id")["player"].nunique()
    checks += [
        _check("Team-matches without exactly 11 starters", len(bad_start) + len(no_apps), 0, detail=bad_start),
        _check("Team-matches with more than 11 players on the pitch at once", len(crowd), 0, detail=crowd),
        _check("Stints ending after the final whistle", len(too_long), 0),
        _check("Players with more minutes than the match lasted", len(over), 0),
        _check("Player IDs with more than one spelling", int((names > 1).sum()), 0),
    ]

    start_form = forms[forms["is_starting"] == 1].groupby(["match_id", "team"]).size()
    checks += [
        _check("Team-matches without a starting formation", len(team_matches - set(start_form.index)), 0),
        _check("Team-match rows in team_match_stats.csv", len(tstats), 2 * n),
    ]

    completed = passes["pass_outcome"].isna()
    no_recipient = int((completed & passes["recipient_id"].isna()).sum())
    xg = shots["statsbomb_xg"].dropna()
    checks += [
        _check("Completed passes without a recipient", no_recipient, 0),
        _check("Shots with StatsBomb xG outside [0, 1]", int(((xg < 0) | (xg > 1)).sum()), 0),
    ]
    summary = {
        "matches": n, "teams": len(teams), "players": int(apps["player_id"].nunique()),
        "passes": int(len(passes)), "pass_completion": round(float(completed.mean()), 4),
        "shots": int(len(shots)), "shot_goals": int(shots["goal"].sum()),
        "first_match": str(matches["match_date"].min()), "last_match": str(matches["match_date"].max()),
    }
    return summary, checks, matches


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def dataset_report(name, workers):
    comp, season = DATASETS[name]["competition"]
    with open(RAW_DIR / "matches" / f"{comp}_{season}.json", "r", encoding="utf-8") as f:
        match_list = json.load(f)
    summary, proc_checks, matches = processed_checks(name)
    raw = raw_checks(match_list, workers)
    listing = [
        _check("Matches in StatsBomb's match file vs processed matches.csv", summary["matches"], len(match_list)),
    ]
    summary.update(events=raw["events_total"], event_goals=raw["goals_total"])
    checks = listing + raw["checks"] + proc_checks
    return {"dataset": name, "label": DATASETS[name]["label"], "summary": summary, "checks": checks}, matches


def cross_league(reports, frames):
    ids = Counter()
    for m in frames.values():
        ids.update(m["match_id"])
    shared_ids = [i for i, c in ids.items() if c > 1]

    player_leagues = defaultdict(dict)
    for name in frames:
        apps = pd.read_csv(dataset_dirs(name)[0] / "appearances.csv", usecols=["player_id", "player", "team", "minutes"])
        for (pid, player, team), mins in apps.groupby(["player_id", "player", "team"])["minutes"].sum().items():
            player_leagues[pid].setdefault("player", player)
            if name not in player_leagues[pid] or mins > player_leagues[pid][name][1]:
                player_leagues[pid][name] = (team, round(float(mins)))  # main team of that league
    movers = []
    for pid, d in player_leagues.items():
        leagues = [k for k in d if k != "player"]
        if len(leagues) > 1:
            movers.append({"player_id": int(pid), "player": d["player"],
                           "stints": {k: {"team": d[k][0], "minutes": d[k][1]} for k in leagues}})
    movers.sort(key=lambda r: -min(s["minutes"] for s in r["stints"].values()))
    return {
        "datasets": list(frames),
        "matches": int(sum(len(m) for m in frames.values())),
        "events": int(sum(r["summary"]["events"] for r in reports)),
        "players": len(player_leagues),
        "checks": [_check("Match IDs shared by two datasets", len(shared_ids), 0, detail=shared_ids)],
        "players_in_two_leagues": len(movers),
        "players_in_two_leagues_examples": movers[:15],
    }


def _fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


def write_markdown(result):
    reps = result["datasets"]
    lines = [
        "# Data-quality report",
        "",
        f"Generated by `python -m src.data.data_quality` on {result['generated_at_utc'][:10]}. "
        "Do not edit by hand. Source: StatsBomb Open Data (data provided by StatsBomb).",
        "",
        "These are **data checks, not model results**. Each check compares two independent records of the",
        "same fact or tests a rule the data must obey; a failed check is listed with the matches it concerns.",
        "",
        "## Coverage",
        "",
        "| Dataset | Matches | Teams | Players | Events | Passes | Pass completion | Shots | Goals (events) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reps:
        s = r["summary"]
        lines.append(f"| {r['label']} | {s['matches']:,} | {s['teams']} | {s['players']:,} | {s['events']:,} | "
                     f"{s['passes']:,} | {100 * s['pass_completion']:.1f} % | {s['shots']:,} | {s['event_goals']:,} |")
    if result.get("cross_league"):
        c = result["cross_league"]
        lines.append(f"| **All {len(c['datasets'])} leagues** | **{c['matches']:,}** | | **{c['players']:,}** | "
                     f"**{c['events']:,}** | | | | |")
    lines += ["", "## Checks", "", "| Check | " + " | ".join(r["dataset"] for r in reps) + " |",
              "|---|" + "---|" * len(reps)]
    names = [c["check"] for c in reps[0]["checks"]]
    for i, name in enumerate(names):
        cells = []
        for r in reps:
            c = r["checks"][i]
            mark = "✓" if c["status"] == "pass" else "✗" if c["status"] == "fail" else "·"
            cells.append(f"{mark} {_fmt(c['value'])}" + ("" if c["status"] == "pass" else f" (expected {_fmt(c['expected'])})"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    total = sum(len(r["checks"]) for r in reps)
    failed = [(r["dataset"], c) for r in reps for c in r["checks"] if c["status"] == "fail"]
    lines += ["", f"**{total - len(failed)} of {total} checks pass.**", ""]
    if failed:
        lines += ["## Failed checks in detail", ""]
        if any(c["check"].startswith("Team-matches with more than 11") for _, c in failed):
            lines += ["About the \"more than 11 players\" check: in the two cases inspected by hand (Tottenham "
                      "3754148, Everton 3754336) a player leaves injured (*Player Off*), a substitute replaces "
                      "him, but StatsBomb's lineup file still shows the injured player coming back (*Player On*) "
                      "at the minute the substitute enters. Each line below lists every *Player On* return of "
                      "that team-match (some are genuine returns after treatment); the other cases have not been "
                      "inspected one by one. The extraction keeps the lineups as published, so these team-matches "
                      "carry a surplus stint. A cleaning rule is planned for the Phase B rebuild of all four "
                      "leagues, so that they stay comparable.", ""]
        for ds, c in failed:
            lines.append(f"* **{ds} — {c['check']}**: {_fmt(c['value'])} (expected {_fmt(c['expected'])}).")
            for d in c.get("detail", []):
                lines.append(f"  * {d}")
            if c.get("detail_count", 0) > len(c.get("detail", [])):
                lines.append(f"  * … {c['detail_count'] - len(c['detail'])} more in `artifacts/data_quality/report.json`")
        lines.append("")
    if result.get("cross_league"):
        c = result["cross_league"]
        lines += ["## Across leagues", "",
                  f"* Match IDs shared by two datasets: {c['checks'][0]['value']} (expected 0).",
                  f"* Players who appear for teams in two of these leagues in the same season "
                  f"(e.g. January transfers): **{c['players_in_two_leagues']}**. These are observed moves, useful "
                  "later for testing whether a player's profile travels between leagues.", ""]
        if c["players_in_two_leagues_examples"]:
            lines += ["| Player | Main team in each league (minutes) |", "|---|---|"]
            for mv in c["players_in_two_leagues_examples"]:
                stints = "; ".join(f"{s['team']} ({s['minutes']:,} min)" for s in mv["stints"].values())
                lines.append(f"| {mv['player']} | {stints} |")
            lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main(datasets, workers=6):
    reports, frames = [], {}
    for name in datasets:
        print(f"Checking {name} ...", flush=True)
        rep, matches = dataset_report(name, workers)
        reports.append(rep)
        frames[name] = matches
        bad = [c["check"] for c in rep["checks"] if c["status"] == "fail"]
        print(f"  {len(rep['checks']) - len(bad)}/{len(rep['checks'])} checks pass" + (f"; failed: {bad}" if bad else ""))
    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "datasets": reports}
    if len(frames) > 1:
        result["cross_league"] = cross_league(reports, frames)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    write_markdown(result)
    print(f"Wrote {REPORT_JSON.relative_to(PROJECT_ROOT)} and {REPORT_MD.relative_to(PROJECT_ROOT)}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=BIG_LEAGUES_2015_16, choices=list(DATASETS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(args.datasets, args.workers)
