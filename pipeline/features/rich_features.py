"""Rich, leakage-safe pre-match feature engineering for Bundesliga matchdays.

Walks chronologically through curated Bundesliga matches, player appearances,
and head coaches using ``BundesligaState``:
  - Extracts strictly pre-kickoff features BEFORE updating state.
  - Tracks player rolling per-90 stats, fatigue (14d/30d minutes), career
    experience, lineup stability, and yellow/red card proneness.
  - Builds a live **Teammate Synergy (Chemistry) Matrix** across all C(11,2)=55
    starting XI pairs (shared games, shared minutes, shrunk PPG & GD, spine
    cohesion).
  - Builds a live **Player-vs-Player (PvP / Nemesis) Duel Matrix** across all
    11x11=121 opposing starting XI pairs (historical H2H win rate, GD edge,
    max nemesis advantage, attackers-vs-defenders edge).
  - Tracks **Head Coach** tenure, new-manager bounce, career PPG/GD,
    coach-vs-coach H2H, tactical formation familiarity, and **Referee** card/home
    tendencies.
  - Exposes ``BundesligaState.extract_match_features(...)`` so the What-If
    Lineup Simulator uses the exact same feature computation as training.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.paths import PROCESSED, ROOT

DATASET_DIR = ROOT / "dataset"

RICH_FEATURE_GROUPS: dict[str, list[str]] = {
    "elo_form_table": [
        "elo_home", "elo_away", "elo_diff", "elo_home_prob",
        "form_pts_home_5", "form_pts_away_5", "form_pts_diff_5",
        "form_gd_home_5", "form_gd_away_5", "form_pts_home_10", "form_pts_away_10",
        "home_venue_ppg_5", "away_venue_ppg_5", "venue_ppg_diff",
        "win_streak_home", "win_streak_away", "unbeaten_streak_home", "unbeaten_streak_away",
        "rest_days_home", "rest_days_away", "rest_diff", "short_rest_home", "short_rest_away",
        "h2h_home_win_rate", "h2h_home_gd", "h2h_games",
        "rank_home", "rank_away", "rank_diff", "pts_home", "pts_away", "pts_diff",
        "gd_home", "gd_away", "gd_diff",
        "pts_from_top_home", "pts_from_top_away", "pts_above_rel_home", "pts_above_rel_away",
        "matchday_norm",
    ],
    "playstyle": [
        "poss_home_5", "poss_away_5", "poss_diff",
        "pass_pct_home_5", "pass_pct_away_5", "pass_pct_diff",
        "shots_for_home_5", "shots_for_away_5", "shots_against_home_5", "shots_against_away_5",
        "shots_diff", "sot_for_home_5", "sot_for_away_5", "sot_diff",
        "shot_acc_home_5", "shot_acc_away_5",
        "corners_home_5", "corners_away_5", "crosses_home_5", "crosses_away_5",
        "longball_pct_home_5", "longball_pct_away_5",
        "tackles_home_5", "tackles_away_5", "interceptions_home_5", "interceptions_away_5",
        "clearances_home_5", "clearances_away_5", "saves_home_5", "saves_away_5",
        "fouls_home_5", "fouls_away_5",
        "yellows_team_home_5", "yellows_team_away_5", "reds_team_home_10", "reds_team_away_10",
    ],
    "xi_player_strength": [
        "xi_goals_p90_home", "xi_goals_p90_away", "xi_goals_p90_diff",
        "xi_assists_p90_home", "xi_assists_p90_away", "xi_assists_p90_diff",
        "xi_ga_p90_home", "xi_ga_p90_away", "xi_ga_p90_diff",
        "xi_shots_p90_home", "xi_shots_p90_away", "xi_sot_p90_home", "xi_sot_p90_away",
        "xi_career_mins_home", "xi_career_mins_away", "xi_career_mins_diff",
        "xi_mins_14d_home", "xi_mins_14d_away", "xi_mins_14d_diff",
        "xi_mins_30d_home", "xi_mins_30d_away",
        "xi_max_mins_14d_home", "xi_max_mins_14d_away",
        "xi_stability_home", "xi_stability_away", "xi_stability_diff",
        "xi_star_share_home", "xi_star_share_away",
        "xi_gk_saves_p90_home", "xi_gk_saves_p90_away",
        "xi_gk_conceded_p90_home", "xi_gk_conceded_p90_away",
        "xi_player_ppg_home", "xi_player_ppg_away", "xi_player_ppg_diff",
        "xi_player_gd_p90_home", "xi_player_gd_p90_away", "xi_player_gd_p90_diff",
    ],
    "xi_chemistry": [
        "xi_chem_familiarity_home", "xi_chem_familiarity_away", "xi_chem_familiarity_diff",
        "xi_chem_shared_games_home", "xi_chem_shared_games_away", "xi_chem_shared_games_diff",
        "xi_chem_shared_mins_home", "xi_chem_shared_mins_away",
        "xi_chem_ppg_home", "xi_chem_ppg_away", "xi_chem_ppg_diff",
        "xi_chem_gd_home", "xi_chem_gd_away", "xi_chem_gd_diff",
        "xi_chem_best_duo_ppg_home", "xi_chem_best_duo_ppg_away",
        "xi_chem_spine_games_home", "xi_chem_spine_games_away",
    ],
    "xi_pvp_duels": [
        "xi_pvp_known_pairs", "xi_pvp_known_ratio",
        "xi_pvp_win_rate_home", "xi_pvp_gd_edge_home",
        "xi_pvp_max_nemesis_home", "xi_pvp_max_nemesis_away",
        "xi_pvp_att_vs_def_edge",
    ],
    "coach_tactics": [
        "coach_tenure_home", "coach_tenure_away", "coach_tenure_diff",
        "coach_new_bounce_home", "coach_new_bounce_away",
        "coach_ppg_home", "coach_ppg_away", "coach_ppg_diff",
        "coach_gd_home", "coach_gd_away", "coach_gd_diff",
        "coach_h2h_home_wr", "coach_h2h_games",
        "formation_fam_home", "formation_fam_away",
        "back3_home", "back3_away",
    ],
    "discipline_referee": [
        "xi_yellow_p90_home", "xi_yellow_p90_away", "xi_yellow_p90_diff",
        "xi_red_rate_home", "xi_red_rate_away",
        "ref_yellows_pg", "ref_reds_pg", "ref_home_wr", "ref_games",
        "match_card_chaos_index",
    ],
    "odds": [
        "odds_home", "odds_draw", "odds_away", "imp_home", "imp_draw", "imp_away",
    ],
}


def all_rich_feature_columns(include_odds: bool = False) -> list[str]:
    cols: list[str] = []
    for gname, gcols in RICH_FEATURE_GROUPS.items():
        if gname == "odds" and not include_odds:
            continue
        cols.extend(gcols)
    return cols


def _implied(odds: Any) -> float:
    try:
        v = float(odds)
        return 1.0 / v if np.isfinite(v) and v > 1.0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def _norm_implied(h: float, d: float, a: float) -> tuple[float, float, float]:
    vals = np.array([h, d, a], dtype=float)
    if np.any(np.isnan(vals)):
        return np.nan, np.nan, np.nan
    s = vals.sum()
    if s <= 0:
        return np.nan, np.nan, np.nan
    return float(vals[0] / s), float(vals[1] / s), float(vals[2] / s)


def _is_back3(formation: Any) -> float:
    if not isinstance(formation, str) or not formation.strip():
        return 0.0
    first = formation.strip().split("-")[0]
    return 1.0 if first in ("3", "5") else 0.0


def _safe_float(val: Any, default: float = np.nan) -> float:
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean_or_nan(vals: list[float]) -> float:
    clean = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else np.nan


def _default_elo() -> float:
    return 1500.0


def _default_table_entry() -> dict[str, int]:
    return {"pts": 0, "gd": 0, "played": 0}


def _default_vec2() -> list[float]:
    return [0.0, 0.0]


def _default_vec3() -> list[float]:
    return [0.0, 0.0, 0.0]


def _default_vec4() -> list[float]:
    return [0.0, 0.0, 0.0, 0.0]


class BundesligaState:
    """Chronological state tracker for leakage-free features & lineup what-ifs."""

    def __init__(self, elo_k: float = 20.0, home_adv: float = 60.0) -> None:
        self.elo_k = elo_k
        self.home_adv = home_adv

        # Team state
        self.elo: dict[str, float] = defaultdict(_default_elo)
        self.team_history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.last_played: dict[str, pd.Timestamp] = {}
        self.table: dict[tuple[int, str], dict[str, int]] = defaultdict(_default_table_entry)
        self.last_xi: dict[str, set[str]] = {}
        self.formation_hist: dict[str, list[str]] = defaultdict(list)

        # Player state: player_id -> list of match dicts (kickoff, team, mins, goals, ...)
        self.player_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.player_names: dict[str, str] = {}
        self.player_positions: dict[str, str] = {}
        self.player_last_team: dict[str, str] = {}

        # Teammate synergy matrix: (min(p1,p2), max(p1,p2)) -> [games, mins, pts, gd]
        self.duo_stats: dict[tuple[str, str], list[float]] = defaultdict(_default_vec4)

        # Player-vs-Player duel matrix: (p_a, p_b) -> [games, wins_a, draws, gd_a]
        # Stored directionally for O(1) lookup!
        self.pvp_stats: dict[tuple[str, str], list[float]] = defaultdict(_default_vec4)

        # Coach state
        self.coach_club_games: dict[tuple[str, str], int] = defaultdict(int)
        self.coach_career: dict[str, list[float]] = defaultdict(_default_vec3)  # [games, pts, gd]
        self.coach_h2h: dict[tuple[str, str], list[float]] = defaultdict(_default_vec2)  # [games, wins_c1]
        self.team_last_coach: dict[str, tuple[str | None, str | None]] = {}

        # Referee state: ref_name -> [games, yellows, reds, home_wins]
        self.ref_stats: dict[str, list[float]] = defaultdict(_default_vec4)

    # ---------- Helpers ----------
    def _team_form(self, team: str, n: int, home_only: bool | None = None) -> tuple[float, float]:
        games = self.team_history[team]
        if home_only is True:
            games = [g for g in games if g["was_home"]]
        elif home_only is False:
            games = [g for g in games if not g["was_home"]]
        recent = games[-n:]
        if not recent:
            return 1.35, 0.0
        return (
            float(np.mean([g["pts"] for g in recent])),
            float(np.mean([g["gd"] for g in recent])),
        )

    def _streaks(self, team: str) -> tuple[float, float]:
        games = self.team_history[team]
        win_s, unb_s = 0, 0
        for g in reversed(games):
            if g["pts"] == 3:
                win_s += 1
            else:
                break
        for g in reversed(games):
            if g["pts"] >= 1:
                unb_s += 1
            else:
                break
        return float(win_s), float(unb_s)

    def _h2h(self, home: str, away: str, n: int = 8) -> tuple[float, float, float]:
        games = [g for g in self.team_history[home] if g["opp"] == away][-n:]
        if not games:
            return 0.5, 0.0, 0.0
        wr = (sum(1.0 for g in games if g["pts"] == 3) + 0.5 * sum(1.0 for g in games if g["pts"] == 1)) / len(games)
        gd = float(np.mean([g["gd"] for g in games]))
        return float(wr), gd, float(len(games))

    def _playstyle_rolling(self, team: str, key: str, n: int = 5) -> float:
        recent = self.team_history[team][-n:]
        return _mean_or_nan([g.get(key, np.nan) for g in recent])

    def _xi_metrics(
        self,
        team: str,
        xi_ids: list[str],
        kickoff: pd.Timestamp,
        xi_pos_groups: dict[str, str] | None = None,
    ) -> dict[str, float]:
        """Compute player strength, fatigue, GK, discipline & chemistry for one starting XI."""
        prior_mins_14 = []
        prior_mins_30 = []
        career_mins = []
        g_p90, a_p90, sh_p90, sot_p90, yc_p90, rc_rate = [], [], [], [], [], []
        p_ppgs, p_gds = [], []
        gk_saves_p90, gk_conc_p90 = [], []

        cut14 = kickoff - pd.Timedelta(days=14)
        cut30 = kickoff - pd.Timedelta(days=30)

        for pid in xi_ids:
            hist = self.player_hist.get(pid, [])
            tot_m = sum(h["mins"] for h in hist)
            career_mins.append(float(tot_m))

            m14 = sum(h["mins"] for h in hist if h["kickoff"] >= cut14)
            m30 = sum(h["mins"] for h in hist if h["kickoff"] >= cut30)
            prior_mins_14.append(float(m14))
            prior_mins_30.append(float(m30))

            recent = hist[-10:]
            rm = sum(h["mins"] for h in recent)
            # Empirical Bayes shrinkage (prior ~270 mins of league-average rates)
            denom = (rm + 270.0) / 90.0
            g_p90.append((sum(h["goals"] for h in recent) + 0.12 * 3.0) / denom)
            a_p90.append((sum(h["assists"] for h in recent) + 0.08 * 3.0) / denom)
            sh_p90.append((sum(h["shots"] for h in recent) + 1.0 * 3.0) / denom)
            sot_p90.append((sum(h["sot"] for h in recent) + 0.35 * 3.0) / denom)
            yc_p90.append((sum(h["yc"] for h in recent) + 0.18 * 3.0) / denom)
            rc_rate.append((sum(h["rc"] for h in recent) + 0.01 * 3.0) / denom)

            # Player on-pitch PPG & GD (shrunk toward 1.35 PPG / 0.0 GD with prior weight 5 games)
            n_g = len(hist)
            p_pts = sum(h["team_pts"] for h in hist)
            p_gd = sum(h["team_gd"] for h in hist)
            p_ppgs.append((p_pts + 5.0 * 1.35) / (n_g + 5.0))
            p_gds.append((p_gd + 0.0) / (n_g + 5.0))

            pg = (xi_pos_groups or {}).get(pid) or self.player_positions.get(pid, "MID")
            if pg == "GK":
                gk_saves_p90.append((sum(h["saves"] for h in recent) + 3.0 * 3.0) / denom)
                gk_conc_p90.append((sum(h["conc"] for h in recent) + 1.4 * 3.0) / denom)

        ga_list = [g + a for g, a in zip(g_p90, a_p90)]
        ga_sum = float(sum(ga_list)) if ga_list else 0.0
        star_share = float(max(ga_list) / ga_sum) if ga_sum > 0 else 0.1

        prev_xi = self.last_xi.get(team)
        stability = float(len(set(xi_ids) & prev_xi) / max(len(xi_ids), 1)) if prev_xi and xi_ids else 0.5

        # Teammate Chemistry Matrix across all C(len(xi), 2) pairs
        pair_games, pair_mins, pair_ppgs, pair_gds, spine_games = [], [], [], [], []
        known_pairs = 0
        total_pairs = 0
        for p1, p2 in combinations(sorted(set(xi_ids)), 2):
            total_pairs += 1
            st = self.duo_stats.get((p1, p2))
            if st and st[0] > 0:
                g, mins, pts, gd = st
                known_pairs += 1
                pair_games.append(g)
                pair_mins.append(mins)
                # Bayes shrinkage toward 1.35 PPG / 0 GD with prior=4 shared games
                pair_ppgs.append((pts + 4.0 * 1.35) / (g + 4.0))
                pair_gds.append(gd / (g + 4.0))
            else:
                pair_games.append(0.0)
                pair_mins.append(0.0)
                pair_ppgs.append(1.35)
                pair_gds.append(0.0)

            pg1 = (xi_pos_groups or {}).get(p1) or self.player_positions.get(p1, "MID")
            pg2 = (xi_pos_groups or {}).get(p2) or self.player_positions.get(p2, "MID")
            if pg1 in ("GK", "DEF", "MID") and pg2 in ("GK", "DEF", "MID"):
                spine_games.append(st[0] if st else 0.0)

        return {
            "goals_p90": float(sum(g_p90)),
            "assists_p90": float(sum(a_p90)),
            "ga_p90": ga_sum,
            "shots_p90": float(sum(sh_p90)),
            "sot_p90": float(sum(sot_p90)),
            "career_mins": float(np.mean(career_mins)) if career_mins else 0.0,
            "mins_14d": float(sum(prior_mins_14)),
            "mins_30d": float(sum(prior_mins_30)),
            "max_mins_14d": float(max(prior_mins_14)) if prior_mins_14 else 0.0,
            "stability": stability,
            "star_share": star_share,
            "gk_saves_p90": float(np.mean(gk_saves_p90)) if gk_saves_p90 else 3.0,
            "gk_conceded_p90": float(np.mean(gk_conc_p90)) if gk_conc_p90 else 1.4,
            "player_ppg": float(np.mean(p_ppgs)) if p_ppgs else 1.35,
            "player_gd_p90": float(np.mean(p_gds)) if p_gds else 0.0,
            "yellow_p90": float(sum(yc_p90)),
            "red_rate": float(sum(rc_rate)),
            "chem_familiarity": float(known_pairs / total_pairs) if total_pairs else 0.0,
            "chem_shared_games": float(np.mean(pair_games)) if pair_games else 0.0,
            "chem_shared_mins": float(np.mean(pair_mins)) if pair_mins else 0.0,
            "chem_ppg": float(np.mean(pair_ppgs)) if pair_ppgs else 1.35,
            "chem_gd": float(np.mean(pair_gds)) if pair_gds else 0.0,
            "chem_best_duo_ppg": float(max(pair_ppgs)) if pair_ppgs else 1.35,
            "chem_spine_games": float(np.mean(spine_games)) if spine_games else 0.0,
        }

    def _pvp_metrics(
        self,
        home_xi: list[str],
        away_xi: list[str],
        home_pos: dict[str, str] | None = None,
        away_pos: dict[str, str] | None = None,
    ) -> dict[str, float]:
        """Compute Player-vs-Player (Nemesis Duel) features across 11x11=121 opposing pairs."""
        known = 0
        total = max(len(home_xi) * len(away_xi), 1)
        wrs: list[float] = []
        gds: list[float] = []
        att_def_gds: list[float] = []

        for hp in home_xi:
            hpg = (home_pos or {}).get(hp) or self.player_positions.get(hp, "MID")
            for ap in away_xi:
                apg = (away_pos or {}).get(ap) or self.player_positions.get(ap, "MID")
                st = self.pvp_stats.get((hp, ap))
                if st and st[0] > 0:
                    g, w, d, gd = st
                    known += 1
                    # Bayes-shrunk win rate (prior = 3 meetings at 0.5)
                    wr = (w + 0.5 * d + 1.5) / (g + 3.0)
                    gd_shrunk = gd / (g + 3.0)
                    wrs.append(wr)
                    gds.append(gd_shrunk)
                    if hpg in ("FWD", "MID") and apg in ("DEF", "GK"):
                        att_def_gds.append(gd_shrunk)

        return {
            "xi_pvp_known_pairs": float(known),
            "xi_pvp_known_ratio": float(known / total),
            "xi_pvp_win_rate_home": float(np.mean(wrs)) if wrs else 0.5,
            "xi_pvp_gd_edge_home": float(np.mean(gds)) if gds else 0.0,
            "xi_pvp_max_nemesis_home": float(max(gds)) if gds else 0.0,
            "xi_pvp_max_nemesis_away": float(-min(gds)) if gds else 0.0,
            "xi_pvp_att_vs_def_edge": float(np.mean(att_def_gds)) if att_def_gds else 0.0,
        }

    # ---------- Public API ----------
    def extract_match_features(
        self,
        *,
        home_slug: str,
        away_slug: str,
        kickoff: pd.Timestamp,
        season_year: int,
        matchday: float | None = None,
        home_xi: list[str] | None = None,
        away_xi: list[str] | None = None,
        home_pos: dict[str, str] | None = None,
        away_pos: dict[str, str] | None = None,
        home_coach_id: str | None = None,
        away_coach_id: str | None = None,
        home_formation: str | None = None,
        away_formation: str | None = None,
        referee: str | None = None,
        odds_home: Any = np.nan,
        odds_draw: Any = np.nan,
        odds_away: Any = np.nan,
    ) -> dict[str, float]:
        """Extract all 110+ strictly pre-kickoff features for a real or hypothetical match."""
        h, a = home_slug, away_slug
        eh, ea = self.elo[h], self.elo[a]
        elo_home_prob = 1.0 / (1.0 + 10.0 ** ((ea - (eh + self.home_adv)) / 400.0))

        fp5h, fg5h = self._team_form(h, 5)
        fp5a, fg5a = self._team_form(a, 5)
        fp10h, _ = self._team_form(h, 10)
        fp10a, _ = self._team_form(a, 10)
        vh5, _ = self._team_form(h, 5, home_only=True)
        va5, _ = self._team_form(a, 5, home_only=False)
        wsh, ush = self._streaks(h)
        wsa, usa = self._streaks(a)

        rest_h = float(min((kickoff - self.last_played[h]).days, 21)) if h in self.last_played else 7.0
        rest_a = float(min((kickoff - self.last_played[a]).days, 21)) if a in self.last_played else 7.0
        h2h_wr, h2h_gd, h2h_n = self._h2h(h, a)

        # Live pre-match league table
        season_teams = {
            t: self.table[(season_year, t)]
            for t in set(list(self.elo.keys()) + [h, a])
            if self.table[(season_year, t)]["played"] > 0 or t in (h, a)
        }
        standings = sorted(
            season_teams.items(),
            key=lambda kv: (kv[1]["pts"], kv[1]["gd"], -kv[1]["played"]),
            reverse=True,
        )
        rank = {t: i + 1 for i, (t, _) in enumerate(standings)}
        top_pts = standings[0][1]["pts"] if standings else 0
        rel_pts = standings[min(15, len(standings) - 1)][1]["pts"] if standings else 0
        pts_h = float(self.table[(season_year, h)]["pts"])
        pts_a = float(self.table[(season_year, a)]["pts"])
        gd_h = float(self.table[(season_year, h)]["gd"])
        gd_a = float(self.table[(season_year, a)]["gd"])

        # Playstyle rolling 5
        poss_h = self._playstyle_rolling(h, "poss")
        poss_a = self._playstyle_rolling(a, "poss")
        pass_h = self._playstyle_rolling(h, "pass_pct")
        pass_a = self._playstyle_rolling(a, "pass_pct")
        sh_f_h = self._playstyle_rolling(h, "shots_for")
        sh_f_a = self._playstyle_rolling(a, "shots_for")
        sh_a_h = self._playstyle_rolling(h, "shots_against")
        sh_a_a = self._playstyle_rolling(a, "shots_against")
        sot_h = self._playstyle_rolling(h, "sot_for")
        sot_a = self._playstyle_rolling(a, "sot_for")

        # Starting XI player strength + chemistry + PvP
        h_xi = home_xi or []
        a_xi = away_xi or []
        xm_h = self._xi_metrics(h, h_xi, kickoff, home_pos)
        xm_a = self._xi_metrics(a, a_xi, kickoff, away_pos)
        pvp = self._pvp_metrics(h_xi, a_xi, home_pos, away_pos)

        # Coach & Tactics
        hc = home_coach_id if isinstance(home_coach_id, str) and home_coach_id else None
        ac = away_coach_id if isinstance(away_coach_id, str) and away_coach_id else None
        ht = float(self.coach_club_games[(hc, h)]) if hc else 10.0
        at = float(self.coach_club_games[(ac, a)]) if ac else 10.0

        def _coach_perf(cid: str | None) -> tuple[float, float]:
            if not cid:
                return 1.35, 0.0
            g, pts, gd = self.coach_career[cid]
            return float((pts + 5.0 * 1.35) / (g + 5.0)), float(gd / (g + 5.0))

        cppg_h, cgd_h = _coach_perf(hc)
        cppg_a, cgd_a = _coach_perf(ac)
        if hc and ac:
            ch_g, ch_w = self.coach_h2h[(hc, ac)]
            ch_wr = float((ch_w + 1.0) / (ch_g + 2.0))
        else:
            ch_g, ch_wr = 0.0, 0.5

        def _form_fam(team: str, form: str | None) -> float:
            recent = self.formation_hist[team][-10:]
            if not recent or not form:
                return 0.5
            return float(sum(1 for f in recent if f == form) / len(recent))

        # Referee
        ref = referee if isinstance(referee, str) and referee else None
        if ref and self.ref_stats[ref][0] > 0:
            rg, ry, rr, rhw = self.ref_stats[ref]
            ref_y = (ry + 3.0 * 4.0) / (rg + 3.0)
            ref_r = (rr + 3.0 * 0.15) / (rg + 3.0)
            ref_hw = (rhw + 3.0 * 0.45) / (rg + 3.0)
        else:
            rg, ref_y, ref_r, ref_hw = 0.0, 4.0, 0.15, 0.45

        oh, od, oa = _safe_float(odds_home), _safe_float(odds_draw), _safe_float(odds_away)
        ih, id_, ia = _norm_implied(_implied(oh), _implied(od), _implied(oa))

        return {
            # Elo / Form / Table
            "elo_home": eh,
            "elo_away": ea,
            "elo_diff": eh - ea,
            "elo_home_prob": elo_home_prob,
            "form_pts_home_5": fp5h,
            "form_pts_away_5": fp5a,
            "form_pts_diff_5": fp5h - fp5a,
            "form_gd_home_5": fg5h,
            "form_gd_away_5": fg5a,
            "form_pts_home_10": fp10h,
            "form_pts_away_10": fp10a,
            "home_venue_ppg_5": vh5,
            "away_venue_ppg_5": va5,
            "venue_ppg_diff": vh5 - va5,
            "win_streak_home": wsh,
            "win_streak_away": wsa,
            "unbeaten_streak_home": ush,
            "unbeaten_streak_away": usa,
            "rest_days_home": rest_h,
            "rest_days_away": rest_a,
            "rest_diff": rest_h - rest_a,
            "short_rest_home": 1.0 if rest_h <= 4 else 0.0,
            "short_rest_away": 1.0 if rest_a <= 4 else 0.0,
            "h2h_home_win_rate": h2h_wr,
            "h2h_home_gd": h2h_gd,
            "h2h_games": h2h_n,
            "rank_home": float(rank.get(h, 9)),
            "rank_away": float(rank.get(a, 9)),
            "rank_diff": float(rank.get(a, 9) - rank.get(h, 9)),
            "pts_home": pts_h,
            "pts_away": pts_a,
            "pts_diff": pts_h - pts_a,
            "gd_home": gd_h,
            "gd_away": gd_a,
            "gd_diff": gd_h - gd_a,
            "pts_from_top_home": pts_h - float(top_pts),
            "pts_from_top_away": pts_a - float(top_pts),
            "pts_above_rel_home": pts_h - float(rel_pts),
            "pts_above_rel_away": pts_a - float(rel_pts),
            "matchday_norm": float(matchday) / 34.0 if matchday is not None and np.isfinite(matchday) else 0.5,
            # Playstyle
            "poss_home_5": poss_h,
            "poss_away_5": poss_a,
            "poss_diff": poss_h - poss_a if np.isfinite(poss_h) and np.isfinite(poss_a) else np.nan,
            "pass_pct_home_5": pass_h,
            "pass_pct_away_5": pass_a,
            "pass_pct_diff": pass_h - pass_a if np.isfinite(pass_h) and np.isfinite(pass_a) else np.nan,
            "shots_for_home_5": sh_f_h,
            "shots_for_away_5": sh_f_a,
            "shots_against_home_5": sh_a_h,
            "shots_against_away_5": sh_a_a,
            "shots_diff": sh_f_h - sh_f_a if np.isfinite(sh_f_h) and np.isfinite(sh_f_a) else np.nan,
            "sot_for_home_5": sot_h,
            "sot_for_away_5": sot_a,
            "sot_diff": sot_h - sot_a if np.isfinite(sot_h) and np.isfinite(sot_a) else np.nan,
            "shot_acc_home_5": self._playstyle_rolling(h, "shot_acc"),
            "shot_acc_away_5": self._playstyle_rolling(a, "shot_acc"),
            "corners_home_5": self._playstyle_rolling(h, "corners"),
            "corners_away_5": self._playstyle_rolling(a, "corners"),
            "crosses_home_5": self._playstyle_rolling(h, "crosses"),
            "crosses_away_5": self._playstyle_rolling(a, "crosses"),
            "longball_pct_home_5": self._playstyle_rolling(h, "longball_pct"),
            "longball_pct_away_5": self._playstyle_rolling(a, "longball_pct"),
            "tackles_home_5": self._playstyle_rolling(h, "tackles"),
            "tackles_away_5": self._playstyle_rolling(a, "tackles"),
            "interceptions_home_5": self._playstyle_rolling(h, "interceptions"),
            "interceptions_away_5": self._playstyle_rolling(a, "interceptions"),
            "clearances_home_5": self._playstyle_rolling(h, "clearances"),
            "clearances_away_5": self._playstyle_rolling(a, "clearances"),
            "saves_home_5": self._playstyle_rolling(h, "saves"),
            "saves_away_5": self._playstyle_rolling(a, "saves"),
            "fouls_home_5": self._playstyle_rolling(h, "fouls"),
            "fouls_away_5": self._playstyle_rolling(a, "fouls"),
            "yellows_team_home_5": self._playstyle_rolling(h, "yellows"),
            "yellows_team_away_5": self._playstyle_rolling(a, "yellows"),
            "reds_team_home_10": self._playstyle_rolling(h, "reds", n=10),
            "reds_team_away_10": self._playstyle_rolling(a, "reds", n=10),
            # Starting XI strength & fatigue
            "xi_goals_p90_home": xm_h["goals_p90"],
            "xi_goals_p90_away": xm_a["goals_p90"],
            "xi_goals_p90_diff": xm_h["goals_p90"] - xm_a["goals_p90"],
            "xi_assists_p90_home": xm_h["assists_p90"],
            "xi_assists_p90_away": xm_a["assists_p90"],
            "xi_assists_p90_diff": xm_h["assists_p90"] - xm_a["assists_p90"],
            "xi_ga_p90_home": xm_h["ga_p90"],
            "xi_ga_p90_away": xm_a["ga_p90"],
            "xi_ga_p90_diff": xm_h["ga_p90"] - xm_a["ga_p90"],
            "xi_shots_p90_home": xm_h["shots_p90"],
            "xi_shots_p90_away": xm_a["shots_p90"],
            "xi_sot_p90_home": xm_h["sot_p90"],
            "xi_sot_p90_away": xm_a["sot_p90"],
            "xi_career_mins_home": xm_h["career_mins"],
            "xi_career_mins_away": xm_a["career_mins"],
            "xi_career_mins_diff": xm_h["career_mins"] - xm_a["career_mins"],
            "xi_mins_14d_home": xm_h["mins_14d"],
            "xi_mins_14d_away": xm_a["mins_14d"],
            "xi_mins_14d_diff": xm_h["mins_14d"] - xm_a["mins_14d"],
            "xi_mins_30d_home": xm_h["mins_30d"],
            "xi_mins_30d_away": xm_a["mins_30d"],
            "xi_max_mins_14d_home": xm_h["max_mins_14d"],
            "xi_max_mins_14d_away": xm_a["max_mins_14d"],
            "xi_stability_home": xm_h["stability"],
            "xi_stability_away": xm_a["stability"],
            "xi_stability_diff": xm_h["stability"] - xm_a["stability"],
            "xi_star_share_home": xm_h["star_share"],
            "xi_star_share_away": xm_a["star_share"],
            "xi_gk_saves_p90_home": xm_h["gk_saves_p90"],
            "xi_gk_saves_p90_away": xm_a["gk_saves_p90"],
            "xi_gk_conceded_p90_home": xm_h["gk_conceded_p90"],
            "xi_gk_conceded_p90_away": xm_a["gk_conceded_p90"],
            "xi_player_ppg_home": xm_h["player_ppg"],
            "xi_player_ppg_away": xm_a["player_ppg"],
            "xi_player_ppg_diff": xm_h["player_ppg"] - xm_a["player_ppg"],
            "xi_player_gd_p90_home": xm_h["player_gd_p90"],
            "xi_player_gd_p90_away": xm_a["player_gd_p90"],
            "xi_player_gd_p90_diff": xm_h["player_gd_p90"] - xm_a["player_gd_p90"],
            # Teammate Chemistry
            "xi_chem_familiarity_home": xm_h["chem_familiarity"],
            "xi_chem_familiarity_away": xm_a["chem_familiarity"],
            "xi_chem_familiarity_diff": xm_h["chem_familiarity"] - xm_a["chem_familiarity"],
            "xi_chem_shared_games_home": xm_h["chem_shared_games"],
            "xi_chem_shared_games_away": xm_a["chem_shared_games"],
            "xi_chem_shared_games_diff": xm_h["chem_shared_games"] - xm_a["chem_shared_games"],
            "xi_chem_shared_mins_home": xm_h["chem_shared_mins"],
            "xi_chem_shared_mins_away": xm_a["chem_shared_mins"],
            "xi_chem_ppg_home": xm_h["chem_ppg"],
            "xi_chem_ppg_away": xm_a["chem_ppg"],
            "xi_chem_ppg_diff": xm_h["chem_ppg"] - xm_a["chem_ppg"],
            "xi_chem_gd_home": xm_h["chem_gd"],
            "xi_chem_gd_away": xm_a["chem_gd"],
            "xi_chem_gd_diff": xm_h["chem_gd"] - xm_a["chem_gd"],
            "xi_chem_best_duo_ppg_home": xm_h["chem_best_duo_ppg"],
            "xi_chem_best_duo_ppg_away": xm_a["chem_best_duo_ppg"],
            "xi_chem_spine_games_home": xm_h["chem_spine_games"],
            "xi_chem_spine_games_away": xm_a["chem_spine_games"],
            # Player-vs-Player Nemesis Duels
            **pvp,
            # Coach & Tactics
            "coach_tenure_home": ht,
            "coach_tenure_away": at,
            "coach_tenure_diff": ht - at,
            "coach_new_bounce_home": 1.0 if ht <= 5 else 0.0,
            "coach_new_bounce_away": 1.0 if at <= 5 else 0.0,
            "coach_ppg_home": cppg_h,
            "coach_ppg_away": cppg_a,
            "coach_ppg_diff": cppg_h - cppg_a,
            "coach_gd_home": cgd_h,
            "coach_gd_away": cgd_a,
            "coach_gd_diff": cgd_h - cgd_a,
            "coach_h2h_home_wr": ch_wr,
            "coach_h2h_games": float(ch_g),
            "formation_fam_home": _form_fam(h, home_formation),
            "formation_fam_away": _form_fam(a, away_formation),
            "back3_home": _is_back3(home_formation),
            "back3_away": _is_back3(away_formation),
            # Discipline & Referee
            "xi_yellow_p90_home": xm_h["yellow_p90"],
            "xi_yellow_p90_away": xm_a["yellow_p90"],
            "xi_yellow_p90_diff": xm_h["yellow_p90"] - xm_a["yellow_p90"],
            "xi_red_rate_home": xm_h["red_rate"],
            "xi_red_rate_away": xm_a["red_rate"],
            "ref_yellows_pg": float(ref_y),
            "ref_reds_pg": float(ref_r),
            "ref_home_wr": float(ref_hw),
            "ref_games": float(rg),
            "match_card_chaos_index": float(ref_y * (xm_h["yellow_p90"] + xm_a["yellow_p90"])),
            # Odds
            "odds_home": oh,
            "odds_draw": od,
            "odds_away": oa,
            "imp_home": ih,
            "imp_draw": id_,
            "imp_away": ia,
        }

    def update_after_match(self, match: pd.Series, apps: pd.DataFrame) -> None:
        """Update all historical state AFTER a finished match."""
        if pd.isna(match.get("result")):
            return
        h, a = match["home_slug"], match["away_slug"]
        hg, ag = int(match["home_goals"]), int(match["away_goals"])
        kickoff = pd.Timestamp(match["kickoff"])
        season = int(match["season_year"])

        eh, ea = self.elo[h], self.elo[a]
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + self.home_adv)) / 400.0))
        if hg > ag:
            score_h, ph, pa = 1.0, 3, 0
        elif hg < ag:
            score_h, ph, pa = 0.0, 0, 3
        else:
            score_h, ph, pa = 0.5, 1, 1

        self.elo[h] = eh + self.elo_k * (score_h - exp_h)
        self.elo[a] = ea + self.elo_k * ((1.0 - score_h) - (1.0 - exp_h))

        def _team_record(side: str, opp: str, pts: int, gd: int, was_home: bool) -> dict[str, Any]:
            other = "away" if side == "home" else "home"
            return {
                "opp": opp,
                "pts": pts,
                "gd": gd,
                "was_home": was_home,
                "poss": _safe_float(match.get(f"{side}_possessionPct")),
                "pass_pct": _safe_float(match.get(f"{side}_passPct")),
                "shots_for": _safe_float(match.get(f"{side}_totalShots")),
                "shots_against": _safe_float(match.get(f"{other}_totalShots")),
                "sot_for": _safe_float(match.get(f"{side}_shotsOnTarget")),
                "shot_acc": _safe_float(match.get(f"{side}_shotPct")),
                "corners": _safe_float(match.get(f"{side}_wonCorners")),
                "crosses": _safe_float(match.get(f"{side}_totalCrosses")),
                "longball_pct": _safe_float(match.get(f"{side}_longballPct")),
                "tackles": _safe_float(match.get(f"{side}_totalTackles")),
                "interceptions": _safe_float(match.get(f"{side}_interceptions")),
                "clearances": _safe_float(match.get(f"{side}_totalClearance")),
                "saves": _safe_float(match.get(f"{side}_saves")),
                "fouls": _safe_float(match.get(f"{side}_foulsCommitted")),
                "yellows": _safe_float(match.get(f"{side}_yellowCards")),
                "reds": _safe_float(match.get(f"{side}_redCards")),
            }

        self.team_history[h].append(_team_record("home", a, ph, hg - ag, True))
        self.team_history[a].append(_team_record("away", h, pa, ag - hg, False))
        self.last_played[h] = kickoff
        self.last_played[a] = kickoff

        self.table[(season, h)]["pts"] += ph
        self.table[(season, a)]["pts"] += pa
        self.table[(season, h)]["gd"] += hg - ag
        self.table[(season, a)]["gd"] += ag - hg
        self.table[(season, h)]["played"] += 1
        self.table[(season, a)]["played"] += 1

        if isinstance(match.get("home_formation"), str) and match["home_formation"]:
            self.formation_hist[h].append(match["home_formation"])
        if isinstance(match.get("away_formation"), str) and match["away_formation"]:
            self.formation_hist[a].append(match["away_formation"])

        # Coaches
        hc = match.get("home_coach_id")
        ac = match.get("away_coach_id")
        if isinstance(hc, str) and hc:
            self.coach_club_games[(hc, h)] += 1
            self.coach_career[hc][0] += 1
            self.coach_career[hc][1] += ph
            self.coach_career[hc][2] += hg - ag
            self.team_last_coach[h] = (hc, match.get("home_coach"))
        if isinstance(ac, str) and ac:
            self.coach_club_games[(ac, a)] += 1
            self.coach_career[ac][0] += 1
            self.coach_career[ac][1] += pa
            self.coach_career[ac][2] += ag - hg
            self.team_last_coach[a] = (ac, match.get("away_coach"))
        if isinstance(hc, str) and hc and isinstance(ac, str) and ac:
            self.coach_h2h[(hc, ac)][0] += 1
            self.coach_h2h[(ac, hc)][0] += 1
            if hg > ag:
                self.coach_h2h[(hc, ac)][1] += 1.0
            elif ag > hg:
                self.coach_h2h[(ac, hc)][1] += 1.0
            else:
                self.coach_h2h[(hc, ac)][1] += 0.5
                self.coach_h2h[(ac, hc)][1] += 0.5

        # Referee
        ref = match.get("referee")
        if isinstance(ref, str) and ref:
            hy = _safe_float(match.get("home_yellowCards"), 0.0)
            ay = _safe_float(match.get("away_yellowCards"), 0.0)
            hr = _safe_float(match.get("home_redCards"), 0.0)
            ar = _safe_float(match.get("away_redCards"), 0.0)
            self.ref_stats[ref][0] += 1.0
            self.ref_stats[ref][1] += hy + ay
            self.ref_stats[ref][2] += hr + ar
            self.ref_stats[ref][3] += 1.0 if hg > ag else 0.0

        # Player appearances, teammate chemistry, and PvP duels
        if apps is None or not len(apps):
            return

        played = apps[apps["played"] == True]  # noqa: E712
        home_played: list[tuple[str, int]] = []
        away_played: list[tuple[str, int]] = []
        home_starters: set[str] = set()
        away_starters: set[str] = set()

        for _, p in played.iterrows():
            pid = str(p["player_id"])
            side = p["side"]
            mins = int(p.get("minutes_played") or 0)
            if mins <= 0:
                continue
            pts = ph if side == "home" else pa
            gd = (hg - ag) if side == "home" else (ag - hg)
            tslug = h if side == "home" else a

            self.player_names[pid] = str(p.get("player_name") or pid)
            self.player_positions[pid] = str(p.get("position_group") or "MID")
            self.player_last_team[pid] = tslug

            self.player_hist[pid].append(
                {
                    "kickoff": kickoff,
                    "team": tslug,
                    "mins": mins,
                    "goals": _safe_float(p.get("goals"), 0.0),
                    "assists": _safe_float(p.get("assists"), 0.0),
                    "shots": _safe_float(p.get("shots"), 0.0),
                    "sot": _safe_float(p.get("shots_on_target"), 0.0),
                    "yc": _safe_float(p.get("yellow_cards"), 0.0),
                    "rc": _safe_float(p.get("red_cards"), 0.0),
                    "saves": _safe_float(p.get("saves"), 0.0),
                    "conc": _safe_float(p.get("goals_conceded"), 0.0),
                    "team_pts": float(pts),
                    "team_gd": float(gd),
                }
            )
            if side == "home":
                home_played.append((pid, mins))
                if bool(p.get("starter")):
                    home_starters.add(pid)
            else:
                away_played.append((pid, mins))
                if bool(p.get("starter")):
                    away_starters.add(pid)

        if home_starters:
            self.last_xi[h] = home_starters
        if away_starters:
            self.last_xi[a] = away_starters

        # Update Teammate Synergy Matrix (for players who played >= 20 mins together)
        for group, pts, gd in ((home_played, ph, hg - ag), (away_played, pa, ag - hg)):
            active = [(pid, m) for pid, m in group if m >= 20]
            for (p1, m1), (p2, m2) in combinations(sorted(active, key=lambda x: x[0]), 2):
                st = self.duo_stats[(p1, p2)]
                st[0] += 1.0
                st[1] += float(min(m1, m2))
                st[2] += float(pts)
                st[3] += float(gd)

        # Update Player-vs-Player Nemesis Matrix (for opposing players >= 20 mins)
        h_active = [pid for pid, m in home_played if m >= 20]
        a_active = [pid for pid, m in away_played if m >= 20]
        for hp in h_active:
            for ap in a_active:
                st_h = self.pvp_stats[(hp, ap)]
                st_a = self.pvp_stats[(ap, hp)]
                st_h[0] += 1.0
                st_a[0] += 1.0
                if hg > ag:
                    st_h[1] += 1.0
                elif ag > hg:
                    st_a[1] += 1.0
                else:
                    st_h[2] += 1.0
                    st_a[2] += 1.0
                st_h[3] += float(hg - ag)
                st_a[3] += float(ag - hg)


def build_rich_feature_matrix(
    matches_df: pd.DataFrame | None = None,
    apps_df: pd.DataFrame | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, BundesligaState]:
    """Build the full leakage-safe feature matrix and return (df, final_state)."""
    if matches_df is None:
        matches_df = pd.read_parquet(DATASET_DIR / "matches.parquet")
    if apps_df is None:
        apps_df = pd.read_parquet(DATASET_DIR / "appearances.parquet")

    matches = matches_df.copy()
    matches["kickoff"] = pd.to_datetime(matches["kickoff"], errors="coerce")
    matches = matches.sort_values("kickoff").reset_index(drop=True)

    apps = apps_df.copy()
    apps_by_event = {eid: grp for eid, grp in apps.groupby("espn_event_id")}

    state = BundesligaState()
    feat_rows: list[dict[str, Any]] = []

    for _, m in matches.iterrows():
        eid = m["espn_event_id"]
        m_apps = apps_by_event.get(eid)
        home_xi, away_xi = [], []
        home_pos, away_pos = {}, {}
        if m_apps is not None and len(m_apps):
            starters = m_apps[m_apps["starter"] == True]  # noqa: E712
            for _, p in starters.iterrows():
                pid = str(p["player_id"])
                pg = str(p.get("position_group") or "MID")
                if p["side"] == "home":
                    home_xi.append(pid)
                    home_pos[pid] = pg
                else:
                    away_xi.append(pid)
                    away_pos[pid] = pg

        oh = m.get("AvgH") if pd.notna(m.get("AvgH")) else m.get("PSH") if pd.notna(m.get("PSH")) else m.get("B365H")
        od = m.get("AvgD") if pd.notna(m.get("AvgD")) else m.get("PSD") if pd.notna(m.get("PSD")) else m.get("B365D")
        oa = m.get("AvgA") if pd.notna(m.get("AvgA")) else m.get("PSA") if pd.notna(m.get("PSA")) else m.get("B365A")

        feats = state.extract_match_features(
            home_slug=m["home_slug"],
            away_slug=m["away_slug"],
            kickoff=pd.Timestamp(m["kickoff"]),
            season_year=int(m["season_year"]),
            matchday=m.get("matchday"),
            home_xi=home_xi,
            away_xi=away_xi,
            home_pos=home_pos,
            away_pos=away_pos,
            home_coach_id=m.get("home_coach_id"),
            away_coach_id=m.get("away_coach_id"),
            home_formation=m.get("home_formation"),
            away_formation=m.get("away_formation"),
            referee=m.get("referee"),
            odds_home=oh,
            odds_draw=od,
            odds_away=oa,
        )
        feats["match_uid"] = m["match_uid"]
        feats["espn_event_id"] = eid
        feats["season_year"] = int(m["season_year"])
        feats["matchday"] = m.get("matchday")
        feats["kickoff"] = m["kickoff"]
        feats["home_slug"] = m["home_slug"]
        feats["away_slug"] = m["away_slug"]
        feats["home_name"] = m.get("home_name")
        feats["away_name"] = m.get("away_name")
        feats["home_goals"] = m.get("home_goals")
        feats["away_goals"] = m.get("away_goals")
        feats["result"] = m.get("result")
        feats["y"] = {"H": 0, "D": 1, "A": 2}.get(m.get("result"))
        feat_rows.append(feats)

        # Strictly update AFTER extracting pre-match features!
        state.update_after_match(m, m_apps)

    out_df = pd.DataFrame(feat_rows)
    if save:
        out_df.to_parquet(PROCESSED / "rich_features.parquet", index=False)
        out_df.to_csv(PROCESSED / "rich_features.csv", index=False)
        out_df.to_parquet(DATASET_DIR / "features.parquet", index=False)
        out_df.to_csv(DATASET_DIR / "features.csv", index=False)
    return out_df, state


if __name__ == "__main__":
    df, st = build_rich_feature_matrix()
    print(f"Rich feature matrix: shape={df.shape}, features={len(all_rich_feature_columns(include_odds=True))}")
    print(f"Tracked players={len(st.player_hist)}, teammate pairs={len(st.duo_stats)}, PvP pairs={len(st.pvp_stats)}")
