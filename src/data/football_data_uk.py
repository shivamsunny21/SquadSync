"""
Match-level results and statistics from football-data.co.uk, including the
CURRENT season (updated by the site roughly weekly).

    python -m src.data.football_data_uk                       # Premier League 2015/16 -> current
    python -m src.data.football_data_uk --all-leagues         # + La Liga, Serie A, Bundesliga, Ligue 1
    python -m src.data.football_data_uk --league SP1          # one league (E0, SP1, I1, D1, F1)
    python -m src.data.football_data_uk --first-season 2005   # longer history
    python -m src.data.football_data_uk --refresh             # re-download every season

What this adds to SquadSync
---------------------------
StatsBomb Open Data has no current-season club events. football-data.co.uk
publishes, for every Premier League match up to the latest weekend: result,
half-time score, referee, shots, shots on target, fouls, corners, cards and
pre-match / closing betting odds. From 2026/27 the files also carry per-team
xG (columns HxG / AxG; checked 2026-12-06: no earlier Premier League season has
them). The site does not state the xG provider, so treat it as a third-party
estimate that is NOT comparable with StatsBomb xG. Pinnacle odds stop part-way
through 2025/26; use the market-average columns (odds_avg_*) for long series.

It is match-level only: no players, no passes, no locations. Use it for team
form, current-season context and match-outcome modelling - not for passing
networks or player compatibility.

Terms: the site states "My data is free" and "All Rights Reserved"; no
redistribution licence is given. Files are therefore cached locally under
data/raw/football_data_uk/ and data/processed/match_results/ (both git-ignored)
and must not be committed or republished. Attribute "football-data.co.uk".

Outputs (data/processed/match_results/):
    epl_matches.csv        one row per match (canonical team names)
    epl_team_matches.csv   one row per team per match (for rolling form features)
    manifest.json          source, seasons, last match date, column availability
    {laliga,seriea,bundesliga,ligue1}_matches.csv / _team_matches.csv / _manifest.json
                           the same for the other four leagues (added 2026-12-15; team names as published
                           by the site, with the abbreviated ones spelled out - see OTHER_TEAM_NAMES)
"""

import argparse
import io
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src.config import RESULTS_DIR, RESULTS_RAW_DIR

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SquadSync-research-script)"}
LEAGUE = "E0"  # English Premier League
# football-data code -> (file prefix, name, the site's page for that country)
LEAGUES = {
    "E0": ("epl", "English Premier League", "englandm.php"),
    "SP1": ("laliga", "Spanish La Liga", "spainm.php"),
    "I1": ("seriea", "Italian Serie A", "italym.php"),
    "D1": ("bundesliga", "German Bundesliga", "germanym.php"),
    "F1": ("ligue1", "French Ligue 1", "francem.php"),
}

# football-data.co.uk short names -> canonical names (StatsBomb spelling where the
# club appears in StatsBomb Open Data, so the 2015/16 season joins to event data).
TEAM_NAMES = {
    "Arsenal": "Arsenal", "Aston Villa": "Aston Villa", "Bournemouth": "AFC Bournemouth",
    "Brentford": "Brentford", "Brighton": "Brighton & Hove Albion", "Burnley": "Burnley",
    "Cardiff": "Cardiff City", "Chelsea": "Chelsea", "Coventry": "Coventry City",
    "Crystal Palace": "Crystal Palace", "Everton": "Everton", "Fulham": "Fulham",
    "Huddersfield": "Huddersfield Town", "Hull": "Hull City", "Ipswich": "Ipswich Town",
    "Leeds": "Leeds United", "Leicester": "Leicester City", "Liverpool": "Liverpool",
    "Luton": "Luton Town", "Man City": "Manchester City", "Man United": "Manchester United",
    "Middlesbrough": "Middlesbrough", "Newcastle": "Newcastle United", "Norwich": "Norwich City",
    "Nott'm Forest": "Nottingham Forest", "Sheffield United": "Sheffield United",
    "Southampton": "Southampton", "Stoke": "Stoke City", "Sunderland": "Sunderland",
    "Swansea": "Swansea City", "Tottenham": "Tottenham Hotspur", "Watford": "Watford",
    "West Brom": "West Bromwich Albion", "West Ham": "West Ham United", "Wigan": "Wigan Athletic",
    "Wolves": "Wolverhampton Wanderers", "Blackburn": "Blackburn Rovers", "Bolton": "Bolton Wanderers",
    "Birmingham": "Birmingham City", "Blackpool": "Blackpool", "QPR": "Queens Park Rangers",
    "Reading": "Reading", "Portsmouth": "Portsmouth", "Derby": "Derby County",
    "Charlton": "Charlton Athletic", "Sheffield Weds": "Sheffield Wednesday",
}

# Other leagues: the site's abbreviations spelled out (everything else is kept as published).
OTHER_TEAM_NAMES = {
    # La Liga
    "Ath Bilbao": "Athletic Club", "Ath Madrid": "Atletico Madrid", "Betis": "Real Betis", "Celta": "Celta Vigo",
    "Espanol": "Espanyol", "La Coruna": "Deportivo La Coruna", "Santander": "Racing Santander",
    "Sociedad": "Real Sociedad", "Sp Gijon": "Sporting Gijon", "Vallecano": "Rayo Vallecano",
    # Serie A
    "Milan": "AC Milan", "Inter": "Inter Milan", "Verona": "Hellas Verona", "Chievo": "Chievo Verona", "Spal": "SPAL",
    # Bundesliga
    "Dortmund": "Borussia Dortmund", "Ein Frankfurt": "Eintracht Frankfurt", "FC Koln": "1. FC Koln",
    "Leverkusen": "Bayer Leverkusen", "M'gladbach": "Borussia Monchengladbach", "Hertha": "Hertha Berlin",
    "Mainz": "Mainz 05", "Hamburg": "Hamburger SV", "Nurnberg": "1. FC Nurnberg",
    # Ligue 1 (two different clubs from Ajaccio)
    "Paris SG": "Paris Saint-Germain", "St Etienne": "Saint-Etienne", "Ajaccio": "AC Ajaccio",
    "Ajaccio GFCO": "Gazelec Ajaccio",
}

# raw column -> tidy column (kept only when present in a season's file)
COLUMNS = {
    "Date": "date", "Time": "kickoff", "HomeTeam": "home_team", "AwayTeam": "away_team",
    "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
    "HTHG": "home_goals_ht", "HTAG": "away_goals_ht", "HTR": "result_ht", "Referee": "referee",
    "HxG": "home_xg", "AxG": "away_xg",
    "HS": "home_shots", "AS": "away_shots", "HST": "home_shots_on_target", "AST": "away_shots_on_target",
    "HF": "home_fouls", "AF": "away_fouls", "HC": "home_corners", "AC": "away_corners",
    "HY": "home_yellows", "AY": "away_yellows", "HR": "home_reds", "AR": "away_reds",
    # odds: market average before kick-off and at close, plus Pinnacle and Bet365
    "AvgH": "odds_avg_home", "AvgD": "odds_avg_draw", "AvgA": "odds_avg_away",
    "AvgCH": "odds_close_avg_home", "AvgCD": "odds_close_avg_draw", "AvgCA": "odds_close_avg_away",
    "PSH": "odds_pinnacle_home", "PSD": "odds_pinnacle_draw", "PSA": "odds_pinnacle_away",
    "B365H": "odds_b365_home", "B365D": "odds_b365_draw", "B365A": "odds_b365_away",
    # older seasons publish the market average as BbAvH/D/A
    "BbAvH": "odds_avg_home", "BbAvD": "odds_avg_draw", "BbAvA": "odds_avg_away",
}


def season_code(start_year):
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year):
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def current_season_start(today=None):
    today = today or datetime.now(timezone.utc).date()
    return today.year if today.month >= 7 else today.year - 1


def download(start_year, league=LEAGUE, refresh=False):
    """Raw CSV text for one season (cached; the current season is always refreshed)."""
    path = RESULTS_RAW_DIR / f"{league}_{season_code(start_year)}.csv"
    is_current = start_year == current_season_start()
    if path.exists() and not refresh and not is_current:
        return path.read_text(encoding="utf-8")
    url = BASE_URL.format(code=season_code(start_year), league=league)
    last = None
    for attempt in range(4):
        try:
            time.sleep(1.0)  # be gentle with a free, single-person site
            r = requests.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            text = r.content.decode("utf-8-sig", errors="replace")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return text
        except requests.RequestException as error:
            last = error
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError(f"Could not download {url}: {last}")


def _parse_dates(values):
    """football-data dates are dd/mm/yyyy (some older files use dd/mm/yy)."""
    long = pd.to_datetime(values, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(values, format="%d/%m/%y", errors="coerce")
    return long.fillna(short).dt.date.astype(str)


def tidy_season(text, start_year, names=None):
    raw = pd.read_csv(io.StringIO(text), encoding_errors="replace", on_bad_lines="skip")
    raw = raw.dropna(how="all")
    raw = raw[raw["HomeTeam"].notna() & raw["FTHG"].notna()]
    keep = {}
    for src, dst in COLUMNS.items():
        if src in raw.columns and dst not in keep.values():
            keep[src] = dst
    df = raw[list(keep)].rename(columns=keep).copy()
    df["date"] = _parse_dates(df["date"])
    df.insert(0, "season", season_label(start_year))
    df["home_team_source"], df["away_team_source"] = df["home_team"], df["away_team"]
    names = TEAM_NAMES if names is None else names
    df["home_team"] = df["home_team"].map(lambda t: names.get(t, t))
    df["away_team"] = df["away_team"].map(lambda t: names.get(t, t))
    return df


def implied_probabilities(df, prefix):
    """Bookmaker odds -> probabilities with the overround removed (normalised)."""
    cols = [f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]
    if not all(c in df for c in cols):
        return None
    inv = 1.0 / df[cols].astype(float)
    return inv.div(inv.sum(axis=1), axis=0).to_numpy()


def team_match_table(matches):
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({
            "season": matches["season"], "date": matches["date"], "match_key": matches["match_key"],
            "team": matches[f"{side}_team"], "opponent": matches[f"{other}_team"], "venue": side,
            "goals_for": matches[f"{side}_goals"], "goals_against": matches[f"{other}_goals"],
        })
        for stat in ("xg", "shots", "shots_on_target", "fouls", "corners", "yellows", "reds"):
            if f"{side}_{stat}" in matches:
                t[f"{stat}_for"] = matches[f"{side}_{stat}"]
                t[f"{stat}_against"] = matches[f"{other}_{stat}"]
        probs = implied_probabilities(matches, "odds_avg")
        if probs is not None:
            win, draw, loss = (probs[:, 0], probs[:, 1], probs[:, 2]) if side == "home" else \
                              (probs[:, 2], probs[:, 1], probs[:, 0])
            t["market_p_win"], t["market_p_draw"], t["market_p_loss"] = win, draw, loss
        rows.append(t)
    tm = pd.concat(rows, ignore_index=True)
    gd = tm["goals_for"] - tm["goals_against"]
    tm["points"] = np.select([gd > 0, gd == 0], [3, 1], 0)
    tm["result"] = np.select([gd > 0, gd == 0], ["W", "D"], "L")
    return tm.sort_values(["date", "match_key", "venue"]).reset_index(drop=True)


def build(first_season=2015, last_season=None, refresh=False, league=LEAGUE):
    last_season = last_season or current_season_start()
    prefix, league_name, page = LEAGUES[league]
    names = TEAM_NAMES if league == "E0" else OTHER_TEAM_NAMES
    print(f"{league_name} ({league})")
    t0 = time.time()
    seasons, frames = {}, []
    for year in range(first_season, last_season + 1):
        try:
            df = tidy_season(download(year, league=league, refresh=refresh), year, names)
        except RuntimeError as error:
            print(f"  WARNING {season_label(year)}: {error}")
            continue
        frames.append(df)
        seasons[season_label(year)] = {
            "matches": int(len(df)), "first_date": df["date"].min(), "last_date": df["date"].max(),
            "has_xg": bool("home_xg" in df and df["home_xg"].notna().any()),
            "has_shots": bool("home_shots" in df and df["home_shots"].notna().any()),
            "has_avg_odds": bool("odds_avg_home" in df and df["odds_avg_home"].notna().any()),
        }
        print(f"  {season_label(year)}: {len(df):3d} matches  {df['date'].min()} -> {df['date'].max()}"
              f"  xG {'yes' if seasons[season_label(year)]['has_xg'] else 'no '}")

    matches = pd.concat(frames, ignore_index=True)
    matches.insert(1, "match_key", matches["date"] + "|" + matches["home_team"] + "|" + matches["away_team"])
    matches = matches.sort_values(["date", "match_key"]).reset_index(drop=True)
    unmapped = sorted(set(matches["home_team_source"]) - set(names)) if league == "E0" else []
    team_matches = team_match_table(matches)

    _validate(matches, team_matches)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_csv(RESULTS_DIR / f"{prefix}_matches.csv", index=False)
    team_matches.to_csv(RESULTS_DIR / f"{prefix}_team_matches.csv", index=False)
    manifest = {
        "source": f"football-data.co.uk (https://www.football-data.co.uk/{page})",
        "terms": "Free to download; 'All Rights Reserved'; no redistribution licence stated - keep local, "
                 "do not commit or republish; attribute football-data.co.uk.",
        "league": f"{league_name} ({league})", "prefix": prefix,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latest_match_date": matches["date"].max(),
        "seasons": seasons,
        "rows": {f"{prefix}_matches.csv": int(len(matches)), f"{prefix}_team_matches.csv": int(len(team_matches))},
        "team_names_without_mapping": unmapped,
        "xg_note": "HxG/AxG provider not stated by football-data.co.uk; not comparable with StatsBomb xG.",
        "build_seconds": round(time.time() - t0, 1),
    }
    manifest_name = "manifest.json" if league == "E0" else f"{prefix}_manifest.json"
    with open(RESULTS_DIR / manifest_name, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {len(matches)} matches / {len(team_matches)} team-match rows; latest match {manifest['latest_match_date']}")
    if unmapped:
        print(f"  NOTE: team names kept as published (no mapping yet): {unmapped}")
    return manifest


def _validate(matches, team_matches):
    assert matches["date"].ne("NaT").all(), "unparsed match dates"
    assert not matches.duplicated("match_key").any(), "duplicate matches"
    assert (matches[["home_goals", "away_goals"]] >= 0).all().all(), "negative goals"
    assert set(matches["result"]) <= {"H", "D", "A"}, "unexpected result codes"
    expected = np.where(matches["home_goals"] > matches["away_goals"], "H",
                        np.where(matches["home_goals"] < matches["away_goals"], "A", "D"))
    assert (matches["result"].to_numpy() == expected).all(), "FTR disagrees with the score"
    assert len(team_matches) == 2 * len(matches)
    per_season = matches.groupby("season").size()
    assert (per_season <= 380).all(), f"more than 380 matches in a season: {per_season[per_season > 380]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-season", type=int, default=2015, help="Start year of the first season (2015 = 2015/16).")
    parser.add_argument("--last-season", type=int, default=None, help="Default: the current season.")
    parser.add_argument("--refresh", action="store_true", help="Re-download every season, not only the current one.")
    parser.add_argument("--league", default=LEAGUE, choices=sorted(LEAGUES), help="football-data league code.")
    parser.add_argument("--all-leagues", action="store_true", help="All five leagues (E0, SP1, I1, D1, F1).")
    args = parser.parse_args()
    for code in (LEAGUES if args.all_leagues else [args.league]):
        build(args.first_season, args.last_season, args.refresh, league=code)
