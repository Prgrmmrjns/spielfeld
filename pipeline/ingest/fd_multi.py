"""Fast, rate-limit-free multi-league ingestor from football-data.co.uk.

Downloads Top-5 European Leagues + 2. Bundesliga (D1, D2, E0, SP1, I1, F1)
across 2019/20 -> 2026/27 (~15,000+ matches) in a few seconds with zero API keys
or rate-limit risk — ideal for reliable weekly live-server refreshes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from pipeline.paths import RAW, SEASONS
from pipeline.team_map import slug_from_fd

FD_MULTI_DIR = RAW / "fd_multi"
FD_MULTI_DIR.mkdir(parents=True, exist_ok=True)

FD_LEAGUES: dict[str, dict[str, Any]] = {
    "D1": {"comp": "ger.1", "name": "Bundesliga", "init_elo": 1550.0, "train_weight": 3.5},
    "D2": {"comp": "ger.2", "name": "2. Bundesliga", "init_elo": 1380.0, "train_weight": 0.8},
    "E0": {"comp": "eng.1", "name": "Premier League", "init_elo": 1600.0, "train_weight": 1.0},
    "SP1": {"comp": "esp.1", "name": "La Liga", "init_elo": 1570.0, "train_weight": 1.0},
    "I1": {"comp": "ita.1", "name": "Serie A", "init_elo": 1560.0, "train_weight": 1.0},
    "F1": {"comp": "fra.1", "name": "Ligue 1", "init_elo": 1520.0, "train_weight": 1.0},
}

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season_code}/{league}.csv"


def _team_slug(league: str, name: str) -> str:
    if league == "D1":
        s = slug_from_fd(name)
        if s:
            return s
    clean = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    # Reuse Bundesliga slug for promoted/relegated D2 teams too!
    if league == "D2":
        s = slug_from_fd(name)
        if s:
            return s
    return f"{league.lower()}_{clean}"


def download_fd_league_season(league: str, season_code: str, force: bool = False) -> Path | None:
    out = FD_MULTI_DIR / f"{league}_{season_code}.csv"
    if out.exists() and not force:
        return out
    url = BASE_URL.format(season_code=season_code, league=league)
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        text = r.content.decode("utf-8", errors="replace")
        if "HomeTeam" not in text.splitlines()[0]:
            return None
        out.write_text(text, encoding="utf-8")
        return out
    except Exception:
        return None


def load_multi_league_fd(
    leagues: list[str] | None = None,
    season_codes: list[str] | None = None,
    refresh_current: bool = True,
) -> pd.DataFrame:
    leagues = leagues or list(FD_LEAGUES.keys())
    season_codes = season_codes or list(SEASONS.keys())
    current_code = sorted(SEASONS.keys())[-1]

    frames: list[pd.DataFrame] = []
    for lg in leagues:
        meta = FD_LEAGUES[lg]
        for sc in season_codes:
            force = refresh_current and (sc == current_code)
            p = download_fd_league_season(lg, sc, force=force)
            if p is None or not p.exists():
                continue
            try:
                raw = pd.read_csv(p, on_bad_lines="skip")
            except Exception:
                continue
            raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "Date", "FTR"]).copy()
            if not len(raw):
                continue

            if "Time" in raw.columns:
                t = raw["Time"].fillna("15:30")
                ko = pd.to_datetime(raw["Date"].astype(str) + " " + t.astype(str), dayfirst=True, errors="coerce")
            else:
                ko = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")

            # Standardized odds (closing/average -> Pinnacle -> Bet365)
            def _pick(cols: list[str]) -> pd.Series:
                s = pd.Series(np.nan, index=raw.index, dtype=float)
                for c in cols:
                    if c in raw.columns:
                        s = s.fillna(pd.to_numeric(raw[c], errors="coerce"))
                return s

            oh = _pick(["AvgCH", "AvgH", "PSCH", "PSH", "B365CH", "B365H"])
            od = _pick(["AvgCD", "AvgD", "PSCD", "PSD", "B365CD", "B365D"])
            oa = _pick(["AvgCA", "AvgA", "PSCA", "PSA", "B365CA", "B365A"])
            # Also opening/early odds for line movement (sharp money signal!)
            oh_open = _pick(["AvgH", "PSH", "B365H"])
            oa_open = _pick(["AvgA", "PSA", "B365A"])

            def _num(col: str) -> pd.Series:
                return pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else pd.Series(np.nan, index=raw.index)

            df = pd.DataFrame(
                {
                    "fd_league": lg,
                    "competition": meta["comp"],
                    "season_code": sc,
                    "season_year": SEASONS[sc]["openliga"],
                    "kickoff": ko,
                    "home_slug": [_team_slug(lg, x) for x in raw["HomeTeam"]],
                    "away_slug": [_team_slug(lg, x) for x in raw["AwayTeam"]],
                    "home_name": raw["HomeTeam"].astype(str),
                    "away_name": raw["AwayTeam"].astype(str),
                    "home_goals": pd.to_numeric(raw["FTHG"], errors="coerce"),
                    "away_goals": pd.to_numeric(raw["FTAG"], errors="coerce"),
                    "ht_home_goals": _num("HTHG"),
                    "ht_away_goals": _num("HTAG"),
                    "result": raw["FTR"].astype(str),
                    "home_shots": _num("HS"),
                    "away_shots": _num("AS"),
                    "home_sot": _num("HST"),
                    "away_sot": _num("AST"),
                    "home_corners": _num("HC"),
                    "away_corners": _num("AC"),
                    "home_fouls": _num("HF"),
                    "away_fouls": _num("AF"),
                    "home_yellows": _num("HY"),
                    "away_yellows": _num("AY"),
                    "home_reds": _num("HR"),
                    "away_reds": _num("AR"),
                    "odds_home": oh,
                    "odds_draw": od,
                    "odds_away": oa,
                    "odds_home_open": oh_open,
                    "odds_away_open": oa_open,
                    "sample_weight": float(meta["train_weight"]),
                }
            )
            df = df.dropna(subset=["kickoff", "home_goals", "away_goals"]).copy()
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("kickoff").reset_index(drop=True)
    return out


if __name__ == "__main__":
    df = load_multi_league_fd()
    print(f"Multi-league FD: {len(df)} matches across {df['competition'].nunique()} leagues")
    print(df["competition"].value_counts().to_dict())
    print("Seasons:", df["season_year"].value_counts().sort_index().to_dict())
