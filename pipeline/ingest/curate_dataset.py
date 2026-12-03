"""Curate the open-source Spielfeld Bundesliga Matchday Dataset (Kaggle-ready).

Merges four public sources into clean relational tables under ``dataset/``:
  1. ESPN public soccer API  — full lineups, exact minutes played, positions,
     per-player stats (goals, assists, shots, cards, fouls, saves), 28 team
     boxscore stats per side, formations, referee, venue, attendance, keyEvents.
  2. weltfussball.de         — head coaches (Trainer) and coach IDs per match.
  3. football-data.co.uk     — closing/average bookmaker odds & xG.
  4. OpenLigaDB              — matchday numbers, team icons, upcoming fixtures.

Outputs (Parquet + CSV in ``dataset/``):
  - ``matches.{parquet,csv}``      — 1 row per match
  - ``appearances.{parquet,csv}``  — 1 row per player-match (starters, subs, bench)
  - ``events.{parquet,csv}``       — 1 row per match event (goals, cards, subs)
  - ``coaches.{parquet,csv}``      — 1 row per match with home/away head coaches
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pipeline.ingest.espn import load_espn_seasons
from pipeline.ingest.football_data import load_all_seasons
from pipeline.ingest.openliga import matches_frame
from pipeline.ingest.weltfussball import load_coaches_seasons
from pipeline.paths import ROOT, SEASONS
from pipeline.team_map import DISPLAY_NAMES

DATASET_DIR = ROOT / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)


def _attach_by_team_and_date(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_date_col: str,
    right_date_col: str,
    right_cols: list[str],
    max_day_diff: int = 1,
) -> pd.DataFrame:
    """Fuzzy date join (±max_day_diff days) on (home_slug, away_slug) to survive UTC/CET shifts."""
    if not len(right):
        out = left.copy()
        for c in right_cols:
            if c not in out.columns:
                out[c] = None
        return out

    l = left.copy()
    r = right[["home_slug", "away_slug", right_date_col] + right_cols].copy()
    l["_ldate"] = pd.to_datetime(l[left_date_col], errors="coerce").dt.normalize()
    r["_rdate"] = pd.to_datetime(r[right_date_col], errors="coerce").dt.normalize()

    # Exact day match first
    merged = l.merge(
        r.drop(columns=[right_date_col]),
        left_on=["_ldate", "home_slug", "away_slug"],
        right_on=["_rdate", "home_slug", "away_slug"],
        how="left",
        suffixes=("", "_dup"),
    )
    merged = merged.drop(columns=["_rdate"], errors="ignore")

    # Fallback ±1 day for unmatched rows
    probe_col = right_cols[0]
    unmatched_idx = merged.index[merged[probe_col].isna()].tolist()
    if unmatched_idx and max_day_diff > 0:
        r_index = r.groupby(["home_slug", "away_slug"])
        for idx in unmatched_idx:
            key = (merged.at[idx, "home_slug"], merged.at[idx, "away_slug"])
            ld = merged.at[idx, "_ldate"]
            if pd.isna(ld) or key not in r_index.groups:
                continue
            cand = r_index.get_group(key)
            diffs = (cand["_rdate"] - ld).abs().dt.days
            best_i = diffs.idxmin()
            if diffs.loc[best_i] <= max_day_diff:
                for c in right_cols:
                    merged.at[idx, c] = cand.at[best_i, c]

    merged = merged.drop(columns=["_ldate"], errors="ignore")
    return merged


def curate(
    years: list[int] | None = None,
    download: bool = True,
    max_workers: int = 8,
    include_coaches: bool = True,
) -> dict[str, pd.DataFrame]:
    years = years or sorted({s["openliga"] for s in SEASONS.values()})
    fd_codes = [k for k, v in SEASONS.items() if v["openliga"] in years]

    print(f"[curate] Seasons: {years} (football-data codes: {fd_codes})")
    print("[curate] Loading ESPN matches, lineups, stats & events...")
    espn_m, espn_a, espn_e = load_espn_seasons(years=years, download=download, max_workers=max_workers)
    print(f"         ESPN: {len(espn_m)} matches, {len(espn_a)} appearances, {len(espn_e)} events")

    coaches_df = pd.DataFrame()
    if include_coaches:
        print("[curate] Loading Weltfussball head coaches...")
        coaches_df = load_coaches_seasons(years=years, download=download, max_workers=max_workers)
        print(f"         Weltfussball: {len(coaches_df)} coach records")

    print("[curate] Loading OpenLigaDB + football-data.co.uk...")
    ol_m = matches_frame(years=years)
    ol_m["kickoff"] = pd.to_datetime(ol_m["kickoff"], utc=True, errors="coerce").dt.tz_convert(None)
    fd_m = load_all_seasons(codes=fd_codes)
    fd_m["kickoff"] = pd.to_datetime(fd_m["kickoff"], utc=True, errors="coerce").dt.tz_convert(None)

    # Build canonical match table anchored on ESPN finished matches, enriched with FD odds + OL matchday + WF coaches
    matches = espn_m.copy()
    matches["match_uid"] = (
        matches["season_year"].astype(str)
        + "_"
        + matches["home_slug"]
        + "_"
        + matches["away_slug"]
        + "_"
        + matches["kickoff"].dt.strftime("%Y%m%d")
    )
    matches["home_name"] = matches["home_slug"].map(DISPLAY_NAMES).fillna(matches["home_name_espn"])
    matches["away_name"] = matches["away_slug"].map(DISPLAY_NAMES).fillna(matches["away_name_espn"])
    matches["result"] = matches.apply(
        lambda r: (
            "H" if pd.notna(r["home_goals"]) and r["home_goals"] > r["away_goals"]
            else "A" if pd.notna(r["home_goals"]) and r["away_goals"] > r["home_goals"]
            else "D" if pd.notna(r["home_goals"])
            else None
        ),
        axis=1,
    )

    # Attach OpenLigaDB matchday & ol_match_id
    matches = _attach_by_team_and_date(
        matches, ol_m, "kickoff", "kickoff", ["ol_match_id", "matchday"]
    )

    # Attach football-data.co.uk odds + shots/xG
    fd_keep = [
        c for c in ("B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA", "MaxH", "MaxD", "MaxA", "HxG", "AxG")
        if c in fd_m.columns
    ]
    matches = _attach_by_team_and_date(matches, fd_m, "kickoff", "kickoff", fd_keep)

    # Attach Weltfussball head coaches
    if len(coaches_df):
        matches = _attach_by_team_and_date(
            matches,
            coaches_df,
            "kickoff",
            "match_date",
            ["home_coach_id", "home_coach", "away_coach_id", "away_coach"],
        )
    else:
        for c in ("home_coach_id", "home_coach", "away_coach_id", "away_coach"):
            matches[c] = None

    # Map match_uid onto appearances, events, coaches
    uid_map = matches.set_index("espn_event_id")["match_uid"].to_dict()
    for df in (espn_a, espn_e):
        if len(df):
            df.insert(0, "match_uid", df["espn_event_id"].map(uid_map))

    # Build clean coaches table aligned with matches
    coaches_out = matches[
        [
            "match_uid", "espn_event_id", "season_year", "matchday", "kickoff",
            "home_slug", "away_slug", "home_coach_id", "home_coach",
            "away_coach_id", "away_coach", "home_formation", "away_formation",
        ]
    ].copy()

    # Save Parquet + CSV in dataset/
    tables = {
        "matches": matches,
        "appearances": espn_a,
        "events": espn_e,
        "coaches": coaches_out,
    }
    for name, df in tables.items():
        df.to_parquet(DATASET_DIR / f"{name}.parquet", index=False)
        df.to_csv(DATASET_DIR / f"{name}.csv", index=False)

    # Write Kaggle dataset-metadata.json
    meta = {
        "title": "Spielfeld — Open Bundesliga Matchday, Lineups, Coaches & Events Dataset",
        "id": "prgrmmrjns/spielfeld-bundesliga-matchday-dataset",
        "licenses": [{"name": "CC-BY-4.0"}],
        "keywords": [
            "football",
            "soccer",
            "bundesliga",
            "sports-analytics",
            "lineups",
            "machine-learning",
        ],
        "description": (
            "Open-source, multi-season Bundesliga matchday dataset containing full starting XIs, "
            "substitutions, exact minutes played, player positions, goals, assists, shots, yellow/red cards, "
            "head coaches, tactical formations, referees, 28 team boxscore stats per side, and bookmaker odds."
        ),
    }
    (DATASET_DIR / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "curated_at": datetime.now(timezone.utc).isoformat(),
        "seasons": years,
        "counts": {k: int(len(v)) for k, v in tables.items()},
        "coach_coverage_pct": round(float(matches["home_coach"].notna().mean() * 100), 1) if len(matches) else 0.0,
        "odds_coverage_pct": round(float(matches["AvgH"].notna().mean() * 100), 1) if len(matches) and "AvgH" in matches else 0.0,
        "unique_players": int(espn_a["player_id"].nunique()) if len(espn_a) else 0,
        "unique_coaches": int(
            pd.concat([matches["home_coach_id"], matches["away_coach_id"]]).dropna().nunique()
        ) if len(matches) else 0,
    }
    (DATASET_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[curate] Summary:", json.dumps(summary, indent=2))
    return tables


def main() -> int:
    ap = argparse.ArgumentParser(description="Curate the open-source Spielfeld Bundesliga dataset.")
    ap.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2021, 2022, 2023, 2024, 2025],
        help="Bundesliga season start years (e.g. 2021 2022 2023 2024 2025)",
    )
    ap.add_argument("--no-download", action="store_true", help="Use cached raw files only")
    ap.add_argument("--no-coaches", action="store_true", help="Skip Weltfussball coach scraping")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers")
    args = ap.parse_args()

    curate(
        years=args.seasons,
        download=not args.no_download,
        max_workers=args.workers,
        include_coaches=not args.no_coaches,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
