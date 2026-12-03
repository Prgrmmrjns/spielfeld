"""Scrape Bundesliga matchday lineups, minutes, stats, and events from ESPN's public API.

Caches every match summary under ``data/raw/espn/{season_year}/event_{id}.json``
so repeated runs are instant and resumable.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from pipeline.paths import RAW, SEASONS
from pipeline.team_map import OL_TO_SLUG, slug_from_ol

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/ger.1"
ESPN_DIR = RAW / "espn"
ESPN_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json",
}

# Additional ESPN-specific team names mapped to canonical slugs
ESPN_TO_SLUG: dict[str, str] = {
    "Bayern Munich": "bayern",
    "FC Bayern Munich": "bayern",
    "Borussia Dortmund": "dortmund",
    "RB Leipzig": "leipzig",
    "Bayer Leverkusen": "leverkusen",
    "Eintracht Frankfurt": "frankfurt",
    "VfL Wolfsburg": "wolfsburg",
    "TSG Hoffenheim": "hoffenheim",
    "VfB Stuttgart": "stuttgart",
    "Borussia Monchengladbach": "gladbach",
    "Borussia Mönchengladbach": "gladbach",
    "Werder Bremen": "bremen",
    "SC Freiburg": "freiburg",
    "FC Augsburg": "augsburg",
    "Mainz": "mainz",
    "1. FSV Mainz 05": "mainz",
    "Mainz 05": "mainz",
    "1. FC Union Berlin": "union",
    "Union Berlin": "union",
    "VfL Bochum": "bochum",
    "VfL Bochum 1848": "bochum",
    "1. FC Cologne": "koeln",
    "FC Cologne": "koeln",
    "1. FC Köln": "koeln",
    "1. FC Heidenheim 1846": "heidenheim",
    "Heidenheim": "heidenheim",
    "SV Darmstadt 98": "darmstadt",
    "Darmstadt": "darmstadt",
    "Schalke 04": "schalke",
    "FC Schalke 04": "schalke",
    "Hertha Berlin": "hertha",
    "Hertha BSC": "hertha",
    "Arminia Bielefeld": "bielefeld",
    "SpVgg Greuther Furth": "fuerth",
    "SpVgg Greuther Fürth": "fuerth",
    "SC Paderborn 07": "paderborn",
    "SC Paderborn": "paderborn",
    "Fortuna Dusseldorf": "duesseldorf",
    "Fortuna Düsseldorf": "duesseldorf",
    "Hamburg SV": "hamburg",
    "Hamburger SV": "hamburg",
    "Hannover 96": "hannover",
    "1. FC Nuremberg": "nuernberg",
    "FC St. Pauli": "stpauli",
    "St. Pauli": "stpauli",
    "Holstein Kiel": "kiel",
    "SV Elversberg": "elversberg",
}

# Normalize ESPN position abbreviations into 4 macro groups
def position_group(abbr: str | None) -> str:
    if not abbr:
        return "UNK"
    a = abbr.upper().strip()
    if a in ("G", "GK"):
        return "GK"
    if any(k in a for k in ("D", "B", "SW")) and a not in ("DM", "CDM", "LDM", "RDM"):
        return "DEF"
    if any(k in a for k in ("M", "AM", "DM", "CM", "LM", "RM", "W")):
        if a in ("LW", "RW", "FW", "F", "CF", "ST", "LF", "RF", "SS"):
            return "FWD"
        return "MID"
    if any(k in a for k in ("F", "S", "CF", "ST", "A")):
        return "FWD"
    return "MID"


def slug_from_espn(name: str | None) -> str | None:
    if not name:
        return None
    if name in ESPN_TO_SLUG:
        return ESPN_TO_SLUG[name]
    if name in OL_TO_SLUG:
        return OL_TO_SLUG[name]
    low = name.lower()
    for k, v in ESPN_TO_SLUG.items():
        if k.lower() == low or k.lower() in low or low in k.lower():
            return v
    return slug_from_ol(name)


def _parse_minute(clock_str: str | None) -> int | None:
    """Parse ESPN clock displayValue like \"45'+2'\" or \"73'\" into integer minute."""
    if not clock_str:
        return None
    m = re.search(r"(\d+)", str(clock_str))
    if not m:
        return None
    base = int(m.group(1))
    extra = re.search(r"\+(\d+)", str(clock_str))
    if extra:
        return min(base + int(extra.group(1)), 105)
    return base


def _get_json(session: requests.Session, url: str, retries: int = 3) -> dict[str, Any]:
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.8 * (attempt + 1))
    return {}


def fetch_season_event_ids(season_year: int, force: bool = False) -> list[dict[str, Any]]:
    """Fetch all Bundesliga event IDs for a season (e.g. 2024 = 2024/25) via ESPN calendar."""
    sdir = ESPN_DIR / str(season_year)
    sdir.mkdir(parents=True, exist_ok=True)
    index_path = sdir / "events_index.json"
    if index_path.exists() and not force:
        return json.loads(index_path.read_text(encoding="utf-8"))

    session = requests.Session()
    # Anchor date in September of the season start year to retrieve the season's calendar
    anchor = f"{season_year}0915"
    first = _get_json(session, f"{ESPN_BASE}/scoreboard?dates={anchor}")
    leagues = first.get("leagues") or []
    calendar = leagues[0].get("calendar", []) if leagues else []

    dates = sorted({c[:10].replace("-", "") for c in calendar if isinstance(c, str) and len(c) >= 10})
    if not dates:
        return []

    events_by_id: dict[str, dict[str, Any]] = {}

    def _fetch_day(d: str) -> list[dict[str, Any]]:
        s = requests.Session()
        data = _get_json(s, f"{ESPN_BASE}/scoreboard?dates={d}")
        return data.get("events") or []

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_day, d): d for d in dates}
        for fut in as_completed(futs):
            try:
                for ev in fut.result():
                    eid = str(ev.get("id"))
                    comp = (ev.get("competitions") or [{}])[0]
                    status = (comp.get("status") or {}).get("type", {})
                    events_by_id[eid] = {
                        "event_id": eid,
                        "date": ev.get("date"),
                        "name": ev.get("name"),
                        "completed": bool(status.get("completed")),
                    }
            except Exception:
                continue

    events = sorted(events_by_id.values(), key=lambda x: x.get("date") or "")
    index_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    return events


def download_season_summaries(
    season_year: int,
    max_workers: int = 8,
    completed_only: bool = True,
    force_index: bool = False,
) -> list[Path]:
    """Download and cache ESPN match summary JSONs for a Bundesliga season."""
    events = fetch_season_event_ids(season_year, force=force_index)
    if completed_only:
        events = [e for e in events if e.get("completed")]

    sdir = ESPN_DIR / str(season_year)
    sdir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    to_fetch: list[tuple[str, Path]] = []
    for ev in events:
        eid = ev["event_id"]
        p = sdir / f"event_{eid}.json"
        paths.append(p)
        if not p.exists():
            to_fetch.append((eid, p))

    if not to_fetch:
        return paths

    def _fetch_one(eid: str, out: Path) -> bool:
        s = requests.Session()
        data = _get_json(s, f"{ESPN_BASE}/summary?event={eid}")
        if data:
            out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return True
        return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_one, eid, out) for eid, out in to_fetch]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                continue

    return [p for p in paths if p.exists()]


def parse_summary(data: dict[str, Any], season_year: int) -> tuple[dict | None, list[dict], list[dict]]:
    """Parse one ESPN summary JSON into (match_row, appearance_rows, event_rows)."""
    header = data.get("header") or {}
    comps = header.get("competitions") or []
    if not comps:
        return None, [], []
    comp = comps[0]
    event_id = str(header.get("id") or comp.get("id") or "")
    kickoff = comp.get("date")
    competitors = comp.get("competitors") or []
    if len(competitors) < 2:
        return None, [], []

    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

    home_name = (home_c.get("team") or {}).get("displayName")
    away_name = (away_c.get("team") or {}).get("displayName")
    home_slug = slug_from_espn(home_name)
    away_slug = slug_from_espn(away_name)
    if not home_slug or not away_slug:
        return None, [], []

    status_done = bool((comp.get("status") or {}).get("type", {}).get("completed"))
    try:
        hg = int(home_c.get("score")) if status_done and home_c.get("score") is not None else None
        ag = int(away_c.get("score")) if status_done and away_c.get("score") is not None else None
    except (ValueError, TypeError):
        hg, ag = None, None

    # Game info: venue, city, attendance, referee
    game_info = data.get("gameInfo") or {}
    venue_obj = game_info.get("venue") or {}
    officials = game_info.get("officials") or []
    referee = officials[0].get("fullName") if officials else None

    # Formations from rosters
    formations: dict[str, str | None] = {"home": None, "away": None}
    for r in data.get("rosters") or []:
        ha = r.get("homeAway")
        if ha in formations:
            formations[ha] = r.get("formation")

    # Boxscore team statistics (28 stats per team!)
    team_stats: dict[str, dict[str, float]] = {"home": {}, "away": {}}
    for bt in (data.get("boxscore") or {}).get("teams") or []:
        tname = (bt.get("team") or {}).get("displayName")
        tslug = slug_from_espn(tname)
        side = "home" if tslug == home_slug else "away" if tslug == away_slug else None
        if side is None:
            continue
        for st in bt.get("statistics") or []:
            sname = st.get("name")
            sval = st.get("displayValue")
            if sname and sval is not None:
                try:
                    team_stats[side][sname] = float(str(sval).replace("%", "").strip())
                except ValueError:
                    pass

    match_row: dict[str, Any] = {
        "espn_event_id": event_id,
        "season_year": season_year,
        "kickoff": kickoff,
        "home_slug": home_slug,
        "away_slug": away_slug,
        "home_name_espn": home_name,
        "away_name_espn": away_name,
        "home_goals": hg,
        "away_goals": ag,
        "finished": status_done,
        "home_formation": formations["home"],
        "away_formation": formations["away"],
        "venue": venue_obj.get("fullName"),
        "city": (venue_obj.get("address") or {}).get("city"),
        "attendance": game_info.get("attendance"),
        "referee": referee,
    }
    for side in ("home", "away"):
        for k, v in team_stats[side].items():
            match_row[f"{side}_{k}"] = v

    # Parse keyEvents for exact sub-in / sub-out / red-card minutes and event table
    sub_in_min: dict[str, int] = {}
    sub_out_min: dict[str, int] = {}
    red_card_min: dict[str, int] = {}
    event_rows: list[dict[str, Any]] = []

    for ev in data.get("keyEvents") or []:
        ev_type = (ev.get("type") or {}).get("text") or ""
        minute = _parse_minute((ev.get("clock") or {}).get("displayValue"))
        team_name = (ev.get("team") or {}).get("displayName")
        team_slug = slug_from_espn(team_name)
        text = ev.get("text") or ""
        parts = ev.get("participants") or []

        p1 = (parts[0].get("athlete") or {}) if len(parts) >= 1 else {}
        p2 = (parts[1].get("athlete") or {}) if len(parts) >= 2 else {}
        p1_id = str(p1.get("id")) if p1.get("id") else None
        p2_id = str(p2.get("id")) if p2.get("id") else None

        ev_lower = ev_type.lower()
        if "substitution" in ev_lower and minute is not None:
            if p1_id:
                sub_in_min[p1_id] = minute
            if p2_id:
                sub_out_min[p2_id] = minute
        elif "red card" in ev_lower and minute is not None and p1_id:
            red_card_min[p1_id] = minute

        if ev_type and ev_type not in ("Kickoff", "Halftime", "End Regular Time", "Full Time"):
            event_rows.append(
                {
                    "espn_event_id": event_id,
                    "season_year": season_year,
                    "kickoff": kickoff,
                    "home_slug": home_slug,
                    "away_slug": away_slug,
                    "team_slug": team_slug,
                    "event_type": ev_type,
                    "minute": minute,
                    "player_id": p1_id,
                    "player_name": p1.get("displayName"),
                    "related_player_id": p2_id,
                    "related_player_name": p2.get("displayName"),
                    "is_injury_sub": "injury" in text.lower() if "substitution" in ev_lower else False,
                    "text": text,
                }
            )

    # Parse rosters into player appearances with exact minutes played
    appearance_rows: list[dict[str, Any]] = []
    for r in data.get("rosters") or []:
        side = r.get("homeAway")
        if side not in ("home", "away"):
            continue
        team_slug = home_slug if side == "home" else away_slug
        opp_slug = away_slug if side == "home" else home_slug

        for p in r.get("roster") or []:
            ath = p.get("athlete") or {}
            pid = str(ath.get("id") or "")
            if not pid:
                continue
            starter = bool(p.get("starter"))
            sub_in = bool(p.get("subbedIn"))
            sub_out = bool(p.get("subbedOut"))
            played = starter or sub_in

            if starter:
                m_in = 0
                m_out = sub_out_min.get(pid, red_card_min.get(pid, 90))
                mins = max(1, min(90, m_out - m_in))
            elif sub_in:
                m_in = sub_in_min.get(pid, 75)
                m_out = sub_out_min.get(pid, red_card_min.get(pid, 90))
                mins = max(1, min(90, max(m_out, m_in + 1) - m_in))
            else:
                m_in = None
                m_out = None
                mins = 0

            # Player stats dict
            pstats: dict[str, float] = {}
            for st in p.get("stats") or []:
                sn = st.get("name")
                sv = st.get("value")
                if sn and sv is not None:
                    try:
                        pstats[sn] = float(sv)
                    except (ValueError, TypeError):
                        pass

            pos_abbr = (p.get("position") or {}).get("abbreviation")
            appearance_rows.append(
                {
                    "espn_event_id": event_id,
                    "season_year": season_year,
                    "kickoff": kickoff,
                    "home_slug": home_slug,
                    "away_slug": away_slug,
                    "team_slug": team_slug,
                    "opp_slug": opp_slug,
                    "side": side,
                    "player_id": pid,
                    "player_name": ath.get("displayName") or ath.get("fullName"),
                    "jersey": p.get("jersey"),
                    "position": pos_abbr,
                    "position_group": position_group(pos_abbr),
                    "formation_place": p.get("formationPlace"),
                    "starter": starter,
                    "subbed_in": sub_in,
                    "subbed_out": sub_out,
                    "played": played,
                    "minute_in": m_in,
                    "minute_out": m_out,
                    "minutes_played": mins,
                    "goals": pstats.get("totalGoals", 0.0),
                    "assists": pstats.get("goalAssists", 0.0),
                    "shots": pstats.get("totalShots", 0.0),
                    "shots_on_target": pstats.get("shotsOnTarget", 0.0),
                    "yellow_cards": pstats.get("yellowCards", 0.0),
                    "red_cards": pstats.get("redCards", 0.0),
                    "fouls_committed": pstats.get("foulsCommitted", 0.0),
                    "fouls_suffered": pstats.get("foulsSuffered", 0.0),
                    "saves": pstats.get("saves", 0.0),
                    "offsides": pstats.get("offsides", 0.0),
                    "goals_conceded": pstats.get("goalsConceded", 0.0),
                }
            )

    return match_row, appearance_rows, event_rows


def load_espn_seasons(
    years: list[int] | None = None,
    download: bool = True,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download (if needed) and parse ESPN matches, appearances, and events."""
    years = years or sorted({s["openliga"] for s in SEASONS.values()})
    match_rows: list[dict] = []
    app_rows: list[dict] = []
    ev_rows: list[dict] = []

    for y in years:
        if download:
            paths = download_season_summaries(y, max_workers=max_workers)
        else:
            sdir = ESPN_DIR / str(y)
            paths = sorted(sdir.glob("event_*.json")) if sdir.exists() else []
        for p in paths:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                m, apps, evs = parse_summary(data, y)
                if m is not None:
                    match_rows.append(m)
                    app_rows.extend(apps)
                    ev_rows.extend(evs)
            except Exception:
                continue

    matches_df = pd.DataFrame(match_rows)
    apps_df = pd.DataFrame(app_rows)
    events_df = pd.DataFrame(ev_rows)

    for df in (matches_df, apps_df, events_df):
        if len(df) and "kickoff" in df.columns:
            df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True, errors="coerce").dt.tz_convert(None)

    if len(matches_df):
        matches_df = matches_df.sort_values("kickoff").drop_duplicates("espn_event_id").reset_index(drop=True)
    if len(apps_df):
        apps_df = apps_df.sort_values(["kickoff", "espn_event_id", "side", "starter"], ascending=[True, True, True, False]).reset_index(drop=True)
    if len(events_df):
        events_df = events_df.sort_values(["kickoff", "espn_event_id", "minute"]).reset_index(drop=True)

    return matches_df, apps_df, events_df


if __name__ == "__main__":
    import sys

    yrs = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [2024, 2025, 2026]
    m, a, e = load_espn_seasons(yrs)
    print(f"ESPN seasons {yrs}: matches={len(m)}, appearances={len(a)}, events={len(e)}")
    if len(m):
        print("Sample match cols:", list(m.columns)[:20])
    if len(a):
        print("Sample appearance:\n", a[a["played"]].head(3)[["player_name", "team_slug", "position", "starter", "minutes_played", "goals", "yellow_cards"]])
