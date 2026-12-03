"""Incremental multi-competition ESPN + football-data.co.uk ingestor.

Supports 10 competitions on ESPN's public JSON API:
  Leagues (training + global player/club state):
    - ger.1 (1. Bundesliga)   [primary prediction target]
    - ger.2 (2. Bundesliga)
    - eng.1 (Premier League)
    - esp.1 (La Liga)
    - ita.1 (Serie A)
    - fra.1 (Ligue 1)
  Cups & Internationals (global fatigue, rest, chemistry, PvP, cross-league Elo):
    - uefa.champions (UEFA Champions League)
    - uefa.europa    (UEFA Europa League)
    - ger.dfb_pokal  (DFB-Pokal)
    - uefa.nations   (UEFA Nations League)

Weekly live-server friendly:
  - Completed past seasons are cached as compact Parquet partitions in
    ``data/cache/espn_multi/{comp}_{season}_{matches|appearances}.parquet``.
  - Running with ``--incremental`` (for weekly GitHub Actions) skips completed
    past seasons and only fetches newly completed matches in the current season,
    taking ~15-25 seconds total across all 10 competitions.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from pipeline.ingest.espn import HEADERS, _parse_minute, position_group, slug_from_espn
from pipeline.paths import DATA, RAW

ESPN_API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
CACHE_DIR = DATA / "cache" / "espn_multi"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FD_MULTI_DIR = RAW / "fd_multi"
FD_MULTI_DIR.mkdir(parents=True, exist_ok=True)

# Competition registry: espn_code -> metadata
COMPETITIONS: dict[str, dict[str, Any]] = {
    "ger.1": {"name": "Bundesliga", "tier": 1, "is_league": True, "is_intl": False, "fd_code": "D1", "init_elo": 1550.0, "train_weight": 3.0},
    "ger.2": {"name": "2. Bundesliga", "tier": 2, "is_league": True, "is_intl": False, "fd_code": "D2", "init_elo": 1380.0, "train_weight": 0.7},
    "eng.1": {"name": "Premier League", "tier": 1, "is_league": True, "is_intl": False, "fd_code": "E0", "init_elo": 1600.0, "train_weight": 1.0},
    "esp.1": {"name": "La Liga", "tier": 1, "is_league": True, "is_intl": False, "fd_code": "SP1", "init_elo": 1570.0, "train_weight": 1.0},
    "ita.1": {"name": "Serie A", "tier": 1, "is_league": True, "is_intl": False, "fd_code": "I1", "init_elo": 1560.0, "train_weight": 1.0},
    "fra.1": {"name": "Ligue 1", "tier": 1, "is_league": True, "is_intl": False, "fd_code": "F1", "init_elo": 1520.0, "train_weight": 1.0},
    "uefa.champions": {"name": "Champions League", "tier": 0, "is_league": False, "is_intl": False, "fd_code": None, "init_elo": 1600.0, "train_weight": 0.0},
    "uefa.europa": {"name": "Europa League", "tier": 0, "is_league": False, "is_intl": False, "fd_code": None, "init_elo": 1520.0, "train_weight": 0.0},
    "ger.dfb_pokal": {"name": "DFB-Pokal", "tier": 0, "is_league": False, "is_intl": False, "fd_code": None, "init_elo": 1400.0, "train_weight": 0.0},
    "uefa.nations": {"name": "Nations League", "tier": 0, "is_league": False, "is_intl": True, "fd_code": None, "init_elo": 1550.0, "train_weight": 0.0},
}

DEFAULT_COMPS = list(COMPETITIONS.keys())
CURRENT_SEASON = 2026


def _canonical_team_key(team_obj: dict[str, Any], is_intl: bool = False) -> str:
    """Use canonical Bundesliga slug when recognized, else stable ESPN team ID."""
    name = team_obj.get("displayName") or team_obj.get("name") or ""
    if not is_intl:
        bl_slug = slug_from_espn(name)
        if bl_slug:
            return bl_slug
    tid = team_obj.get("id")
    if tid:
        prefix = "intl" if is_intl else "club"
        return f"{prefix}_{tid}"
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _get_json(session: requests.Session, url: str, retries: int = 4) -> dict[str, Any]:
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=20)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (2 ** attempt))
                continue
            if r.status_code in (400, 404):
                return {}
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries - 1:
                return {}
            time.sleep(1.0 * (2 ** attempt))
    return {}


def list_competition_events(comp: str, season_year: int) -> list[dict[str, Any]]:
    """Discover all completed event IDs for (comp, season_year) in 2 fast HTTP calls.

    ESPN's ``dates=YYYY&limit=500`` returns events in calendar year YYYY; querying
    both ``season_year`` and ``season_year + 1`` and filtering to the season window
    (Jul 1 of season_year through Jun 30 of season_year+1) captures 100% of matches.
    """
    session = requests.Session()
    start_ts = pd.Timestamp(f"{season_year}-07-01", tz="UTC")
    end_ts = pd.Timestamp(f"{season_year + 1}-06-30 23:59:59", tz="UTC")

    events: dict[str, dict[str, Any]] = {}
    for cal_year in (season_year, season_year + 1):
        data = _get_json(session, f"{ESPN_API}/{comp}/scoreboard?dates={cal_year}&limit=500")
        for ev in data.get("events") or []:
            eid = str(ev.get("id") or "")
            if not eid:
                continue
            dt = pd.to_datetime(ev.get("date"), utc=True, errors="coerce")
            if pd.isna(dt) or not (start_ts <= dt <= end_ts):
                continue
            comp0 = (ev.get("competitions") or [{}])[0]
            completed = bool((comp0.get("status") or {}).get("type", {}).get("completed"))
            if completed:
                events[eid] = {"event_id": eid, "date": ev.get("date")}
    return sorted(events.values(), key=lambda x: x["date"] or "")


def parse_multi_summary(
    data: dict[str, Any], comp: str, season_year: int
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Parse one ESPN summary JSON into compact (match_row, appearance_rows)."""
    header = data.get("header") or {}
    comps = header.get("competitions") or []
    if not comps:
        return None, []
    c0 = comps[0]
    event_id = str(header.get("id") or c0.get("id") or "")
    kickoff = c0.get("date")
    competitors = c0.get("competitors") or []
    if len(competitors) < 2:
        return None, []

    meta = COMPETITIONS[comp]
    is_intl = bool(meta["is_intl"])

    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

    home_team = home_c.get("team") or {}
    away_team = away_c.get("team") or {}
    home_slug = _canonical_team_key(home_team, is_intl=is_intl)
    away_slug = _canonical_team_key(away_team, is_intl=is_intl)

    done = bool((c0.get("status") or {}).get("type", {}).get("completed"))
    if not done:
        return None, []
    try:
        hg = int(home_c.get("score"))
        ag = int(away_c.get("score"))
    except (ValueError, TypeError):
        return None, []

    result = "H" if hg > ag else "A" if ag > hg else "D"

    game_info = data.get("gameInfo") or {}
    officials = game_info.get("officials") or []
    referee = officials[0].get("fullName") if officials else None

    formations = {"home": None, "away": None}
    for r in data.get("rosters") or []:
        ha = r.get("homeAway")
        if ha in formations:
            formations[ha] = r.get("formation")

    # Boxscore team stats
    team_stats: dict[str, dict[str, float]] = {"home": {}, "away": {}}
    home_tid = str(home_team.get("id") or "")
    away_tid = str(away_team.get("id") or "")
    for bt in (data.get("boxscore") or {}).get("teams") or []:
        bt_id = str((bt.get("team") or {}).get("id") or "")
        side = "home" if bt_id == home_tid else "away" if bt_id == away_tid else None
        if side is None:
            continue
        for st in bt.get("statistics") or []:
            sn = st.get("name")
            sv = st.get("displayValue")
            if sn and sv is not None:
                try:
                    team_stats[side][sn] = float(str(sv).replace("%", "").strip())
                except ValueError:
                    pass

    match_row: dict[str, Any] = {
        "espn_event_id": event_id,
        "competition": comp,
        "season_year": season_year,
        "is_league": meta["is_league"],
        "is_intl": is_intl,
        "kickoff": kickoff,
        "home_slug": home_slug,
        "away_slug": away_slug,
        "home_name": home_team.get("displayName"),
        "away_name": away_team.get("displayName"),
        "home_goals": hg,
        "away_goals": ag,
        "result": result,
        "home_formation": formations["home"],
        "away_formation": formations["away"],
        "attendance": game_info.get("attendance"),
        "referee": referee,
    }
    keep_stats = (
        "possessionPct", "passPct", "totalShots", "shotsOnTarget", "shotPct",
        "wonCorners", "totalCrosses", "longballPct", "totalTackles",
        "interceptions", "totalClearance", "saves", "foulsCommitted",
        "yellowCards", "redCards",
    )
    for side in ("home", "away"):
        for sk in keep_stats:
            match_row[f"{side}_{sk}"] = team_stats[side].get(sk)

    # Exact sub/red-card minutes from keyEvents
    sub_in_min: dict[str, int] = {}
    sub_out_min: dict[str, int] = {}
    red_min: dict[str, int] = {}
    for ev in data.get("keyEvents") or []:
        etype = ((ev.get("type") or {}).get("text") or "").lower()
        minute = _parse_minute((ev.get("clock") or {}).get("displayValue"))
        if minute is None:
            continue
        parts = ev.get("participants") or []
        p1 = str((parts[0].get("athlete") or {}).get("id") or "") if len(parts) >= 1 else ""
        p2 = str((parts[1].get("athlete") or {}).get("id") or "") if len(parts) >= 2 else ""
        if "substitution" in etype:
            if p1:
                sub_in_min[p1] = minute
            if p2:
                sub_out_min[p2] = minute
        elif "red card" in etype and p1:
            red_min[p1] = minute

    app_rows: list[dict[str, Any]] = []
    for r in data.get("rosters") or []:
        side = r.get("homeAway")
        if side not in ("home", "away"):
            continue
        tslug = home_slug if side == "home" else away_slug
        for p in r.get("roster") or []:
            ath = p.get("athlete") or {}
            pid = str(ath.get("id") or "")
            if not pid:
                continue
            starter = bool(p.get("starter"))
            sub_in = bool(p.get("subbedIn"))
            played = starter or sub_in
            if not played:
                continue  # keep parquet compact: only players who actually played

            if starter:
                m_out = sub_out_min.get(pid, red_min.get(pid, 90))
                mins = max(1, min(90, m_out))
            else:
                m_in = sub_in_min.get(pid, 75)
                m_out = sub_out_min.get(pid, red_min.get(pid, 90))
                mins = max(1, min(90, max(m_out, m_in + 1) - m_in))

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
            app_rows.append(
                {
                    "espn_event_id": event_id,
                    "competition": comp,
                    "season_year": season_year,
                    "side": side,
                    "team_slug": tslug,
                    "player_id": pid,
                    "player_name": ath.get("displayName") or ath.get("fullName"),
                    "position_group": position_group(pos_abbr),
                    "starter": starter,
                    "played": True,
                    "minutes_played": mins,
                    "goals": pstats.get("totalGoals", 0.0),
                    "assists": pstats.get("goalAssists", 0.0),
                    "shots": pstats.get("totalShots", 0.0),
                    "shots_on_target": pstats.get("shotsOnTarget", 0.0),
                    "yellow_cards": pstats.get("yellowCards", 0.0),
                    "red_cards": pstats.get("redCards", 0.0),
                    "saves": pstats.get("saves", 0.0),
                    "goals_conceded": pstats.get("goalsConceded", 0.0),
                }
            )

    return match_row, app_rows


def sync_competition_season(
    comp: str,
    season_year: int,
    max_workers: int = 12,
    incremental: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download & cache one (competition, season) partition. Incremental for current season."""
    m_path = CACHE_DIR / f"{comp}_{season_year}_matches.parquet"
    a_path = CACHE_DIR / f"{comp}_{season_year}_appearances.parquet"

    # Past seasons are immutable once cached
    if incremental and season_year < CURRENT_SEASON and m_path.exists() and a_path.exists():
        return pd.read_parquet(m_path), pd.read_parquet(a_path)

    existing_m = pd.read_parquet(m_path) if m_path.exists() else pd.DataFrame()
    existing_a = pd.read_parquet(a_path) if a_path.exists() else pd.DataFrame()
    seen_ids = set(existing_m["espn_event_id"].astype(str)) if len(existing_m) else set()

    # Reuse already-downloaded raw ger.1 files if present!
    raw_bl_dir = RAW / "espn" / str(season_year)
    if comp == "ger.1" and raw_bl_dir.exists() and len(list(raw_bl_dir.glob("event_*.json"))) >= 50:
        local_ids = [p.stem.replace("event_", "") for p in sorted(raw_bl_dir.glob("event_*.json"))]
        missing = [eid for eid in local_ids if eid not in seen_ids]
        if season_year == CURRENT_SEASON:
            events = list_competition_events(comp, season_year)
            for e in events:
                if e["event_id"] not in seen_ids and e["event_id"] not in missing:
                    missing.append(e["event_id"])
    else:
        events = list_competition_events(comp, season_year)
        missing = [e["event_id"] for e in events if e["event_id"] not in seen_ids]

    if not missing:
        return existing_m, existing_a

    new_m: list[dict[str, Any]] = []
    new_a: list[dict[str, Any]] = []

    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    shared_session = requests.Session()
    shared_session.mount("https://", adapter)

    def _fetch(eid: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        if comp == "ger.1":
            local = raw_bl_dir / f"event_{eid}.json"
            if local.exists():
                return parse_multi_summary(json.loads(local.read_text(encoding="utf-8")), comp, season_year)
        data = _get_json(shared_session, f"{ESPN_API}/{comp}/summary?event={eid}")
        if not data:
            return None, []
        return parse_multi_summary(data, comp, season_year)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch, eid) for eid in missing]
        for fut in as_completed(futs):
            try:
                mr, ar = fut.result()
                if mr is not None:
                    new_m.append(mr)
                    new_a.extend(ar)
            except Exception:
                continue

    m_df = pd.concat([existing_m, pd.DataFrame(new_m)], ignore_index=True) if new_m else existing_m
    a_df = pd.concat([existing_a, pd.DataFrame(new_a)], ignore_index=True) if new_a else existing_a

    if len(m_df):
        m_df["kickoff"] = pd.to_datetime(m_df["kickoff"], utc=True, errors="coerce").dt.tz_convert(None)
        m_df = m_df.drop_duplicates("espn_event_id").sort_values("kickoff").reset_index(drop=True)
        m_df.to_parquet(m_path, index=False)
    if len(a_df):
        a_df = a_df.drop_duplicates(["espn_event_id", "player_id"]).reset_index(drop=True)
        a_df.to_parquet(a_path, index=False)

    return m_df, a_df


def sync_all(
    comps: list[str] | None = None,
    seasons: list[int] | None = None,
    max_workers: int = 12,
    incremental: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comps = comps or DEFAULT_COMPS
    seasons = seasons or [2021, 2022, 2023, 2024, 2025, 2026]

    m_frames: list[pd.DataFrame] = []
    a_frames: list[pd.DataFrame] = []

    for comp in comps:
        comp_m = 0
        for y in seasons:
            m_df, a_df = sync_competition_season(comp, y, max_workers=max_workers, incremental=incremental)
            if len(m_df):
                m_frames.append(m_df)
                comp_m += len(m_df)
            if len(a_df):
                a_frames.append(a_df)
        print(f"[espn_multi] {comp:16s}: {comp_m:5d} matches cached")

    all_m = pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame()
    all_a = pd.concat(a_frames, ignore_index=True) if a_frames else pd.DataFrame()
    if len(all_m):
        all_m["kickoff"] = pd.to_datetime(all_m["kickoff"], errors="coerce")
        all_m = all_m.drop_duplicates("espn_event_id").sort_values("kickoff").reset_index(drop=True)
    if len(all_a):
        all_a = all_a.drop_duplicates(["espn_event_id", "player_id"]).reset_index(drop=True)

    print(f"[espn_multi] TOTAL: {len(all_m)} matches, {len(all_a)} player appearances")
    return all_m, all_a


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync multi-league ESPN dataset (incremental & weekly-safe).")
    ap.add_argument("--seasons", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--comps", type=str, nargs="+", default=DEFAULT_COMPS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--full-refresh", action="store_true", help="Re-check past seasons too")
    args = ap.parse_args()

    sync_all(
        comps=args.comps,
        seasons=args.seasons,
        max_workers=args.workers,
        incremental=not args.full_refresh,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
