"""Global multi-competition, leakage-safe feature engine for Spielfeld.

Walks chronologically through ALL 10 competitions (Top-5 Europe, 2. Bundesliga,
Champions League, Europa League, DFB-Pokal, Nations League):
  - Cups & internationals update club Elo, attack/defense ratings, true rest
    days, midweek cup/UCL congestion, international-break minutes, player
    rolling per-90 stats, teammate chemistry, and PvP nemesis duels.
  - Emits training/prediction feature rows for league matches (with Bundesliga
    ``ger.1`` as the primary target).
  - Includes an online **Dixon-Coles-inspired Poisson Attack/Defense Rating**
    plus **Margin-of-Victory Club Elo** with seasonal mean-reversion.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipeline.ingest.espn_multi import COMPETITIONS, sync_all
from pipeline.ingest.football_data import load_all_seasons as load_fd_bl
from pipeline.ingest.weltfussball import load_coaches_seasons
from pipeline.paths import PROCESSED, ROOT

DATASET_DIR = ROOT / "dataset"

GLOBAL_FEATURE_GROUPS: dict[str, list[str]] = {
    "elo_poisson": [
        "elo_home", "elo_away", "elo_diff", "elo_home_prob",
        "att_home", "def_home", "att_away", "def_away",
        "exp_hg", "exp_ag", "exp_gd",
        "pois_p_home", "pois_p_draw", "pois_p_away",
    ],
    "form_table": [
        "form_pts_home_5", "form_pts_away_5", "form_pts_diff_5",
        "form_gd_home_5", "form_gd_away_5",
        "form_pts_home_10", "form_pts_away_10", "form_pts_diff_10",
        "home_venue_ppg_5", "away_venue_ppg_5", "venue_ppg_diff",
        "win_streak_home", "win_streak_away", "unbeaten_streak_home", "unbeaten_streak_away",
        "h2h_home_win_rate", "h2h_home_gd", "h2h_games",
        "rank_home", "rank_away", "rank_diff",
        "ppg_season_home", "ppg_season_away", "ppg_season_diff",
        "gd_pg_home", "gd_pg_away", "gd_pg_diff",
        "matchday_norm", "is_bundesliga", "league_home_win_rate",
    ],
    "congestion_fatigue": [
        "rest_days_home", "rest_days_away", "rest_diff",
        "midweek_cup_home", "midweek_cup_away",
        "xi_mins_7d_home", "xi_mins_7d_away", "xi_mins_7d_diff",
        "xi_mins_14d_home", "xi_mins_14d_away", "xi_mins_14d_diff",
        "xi_mins_30d_home", "xi_mins_30d_away",
        "xi_max_mins_14d_home", "xi_max_mins_14d_away",
        "xi_intl_mins_14d_home", "xi_intl_mins_14d_away", "xi_intl_mins_14d_diff",
    ],
    "playstyle": [
        "poss_home_5", "poss_away_5", "poss_diff",
        "pass_pct_home_5", "pass_pct_away_5", "pass_pct_diff",
        "shots_for_home_5", "shots_for_away_5", "shots_against_home_5", "shots_against_away_5",
        "shots_diff", "sot_for_home_5", "sot_for_away_5", "sot_diff",
        "sot_against_home_5", "sot_against_away_5", "sot_ratio_diff",
        "corners_home_5", "corners_away_5",
        "tackles_home_5", "tackles_away_5",
        "interceptions_home_5", "interceptions_away_5",
        "saves_home_5", "saves_away_5",
        "fouls_home_5", "fouls_away_5",
        "yellows_team_home_5", "yellows_team_away_5",
    ],
    "xi_player_strength": [
        "xi_goals_p90_home", "xi_goals_p90_away", "xi_goals_p90_diff",
        "xi_assists_p90_home", "xi_assists_p90_away", "xi_assists_p90_diff",
        "xi_ga_p90_home", "xi_ga_p90_away", "xi_ga_p90_diff",
        "xi_shots_p90_home", "xi_shots_p90_away", "xi_sot_p90_home", "xi_sot_p90_away",
        "xi_career_mins_home", "xi_career_mins_away", "xi_career_mins_diff",
        "xi_stability_home", "xi_stability_away", "xi_stability_diff",
        "xi_star_share_home", "xi_star_share_away",
        "xi_gk_saves_p90_home", "xi_gk_saves_p90_away",
        "xi_gk_conceded_p90_home", "xi_gk_conceded_p90_away",
        "xi_player_ppg_home", "xi_player_ppg_away", "xi_player_ppg_diff",
        "xi_player_elo_gd_home", "xi_player_elo_gd_away", "xi_player_elo_gd_diff",
    ],
    "xi_chemistry": [
        "xi_chem_familiarity_home", "xi_chem_familiarity_away", "xi_chem_familiarity_diff",
        "xi_chem_shared_games_home", "xi_chem_shared_games_away", "xi_chem_shared_games_diff",
        "xi_chem_ppg_home", "xi_chem_ppg_away", "xi_chem_ppg_diff",
        "xi_chem_gd_home", "xi_chem_gd_away", "xi_chem_gd_diff",
        "xi_chem_spine_games_home", "xi_chem_spine_games_away",
    ],
    "xi_pvp_duels": [
        "xi_pvp_known_pairs", "xi_pvp_known_ratio",
        "xi_pvp_win_rate_home", "xi_pvp_gd_edge_home",
        "xi_pvp_max_nemesis_home", "xi_pvp_max_nemesis_away",
        "xi_pvp_att_vs_def_edge",
    ],
    "tactics_referee": [
        "formation_fam_home", "formation_fam_away", "back3_home", "back3_away",
        "xi_yellow_p90_home", "xi_yellow_p90_away", "xi_yellow_p90_diff",
        "xi_red_rate_home", "xi_red_rate_away",
        "ref_yellows_pg", "ref_reds_pg", "ref_home_wr", "ref_games",
        "match_card_chaos_index",
    ],
}


def all_global_feature_columns() -> list[str]:
    cols: list[str] = []
    for gcols in GLOBAL_FEATURE_GROUPS.values():
        cols.extend(gcols)
    return cols


def _poisson_hda(lam_h: float, lam_a: float, max_g: int = 8) -> tuple[float, float, float]:
    """Compute exact Poisson H/D/A probabilities from expected goals (with slight low-score draw boost)."""
    lh = max(0.2, min(4.5, lam_h))
    la = max(0.2, min(4.5, lam_a))
    ph_vec = [math.exp(-lh) * (lh ** k) / math.factorial(k) for k in range(max_g + 1)]
    pa_vec = [math.exp(-la) * (la ** k) / math.factorial(k) for k in range(max_g + 1)]
    p_h = p_d = p_a = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            p = ph_vec[i] * pa_vec[j]
            if i > j:
                p_h += p
            elif i == j:
                p_d += p
            else:
                p_a += p
    tot = p_h + p_d + p_a
    return (p_h / tot, p_d / tot, p_a / tot) if tot > 0 else (0.44, 0.26, 0.30)


def _safe_float(val: Any, default: float = np.nan) -> float:
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean_or_nan(vals: list[float]) -> float:
    clean = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else np.nan


def _is_back3(formation: Any) -> float:
    if not isinstance(formation, str) or not formation.strip():
        return 0.0
    return 1.0 if formation.strip().split("-")[0] in ("3", "5") else 0.0


def _default_table_entry() -> dict[str, int]:
    return {"pts": 0, "gd": 0, "played": 0}


def _default_vec2() -> list[float]:
    return [0.0, 0.0]


def _default_vec4() -> list[float]:
    return [0.0, 0.0, 0.0, 0.0]


class GlobalFootballState:
    """Chronological cross-competition state for clubs, players, chemistry, and PvP."""

    def __init__(self, elo_k: float = 22.0, home_adv: float = 65.0) -> None:
        self.elo_k = elo_k
        self.home_adv = home_adv

        # Club Elo + Attack/Defense log-rate ratings (Poisson)
        self.elo: dict[str, float] = {}
        self.att: dict[str, float] = defaultdict(float)  # log-scale attack strength (0 = average)
        self.defn: dict[str, float] = defaultdict(float)  # log-scale defense weakness (0 = average, lower = better)
        self.last_season_seen: dict[str, int] = {}

        # Team histories (league + cup)
        self.team_history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.last_played: dict[str, pd.Timestamp] = {}
        self.last_cup_played: dict[str, pd.Timestamp] = {}
        self.table: dict[tuple[str, int, str], dict[str, int]] = defaultdict(_default_table_entry)
        self.last_xi: dict[str, set[str]] = {}
        self.formation_hist: dict[str, list[str]] = defaultdict(list)

        # League rolling home-win rate
        self.league_hw: dict[str, list[float]] = defaultdict(list)

        # Player global state (across ALL 10 competitions!)
        self.player_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.player_names: dict[str, str] = {}
        self.player_positions: dict[str, str] = {}
        self.player_last_club: dict[str, str] = {}

        # Global Teammate Synergy & PvP Nemesis Matrices
        self.duo_stats: dict[tuple[str, str], list[float]] = defaultdict(_default_vec4)
        self.pvp_stats: dict[tuple[str, str], list[float]] = defaultdict(_default_vec4)

        # Referee state
        self.ref_stats: dict[str, list[float]] = defaultdict(_default_vec4)

    def _get_elo(self, team: str, comp: str, season: int) -> float:
        init = float(COMPETITIONS.get(comp, {}).get("init_elo", 1500.0))
        if team not in self.elo:
            self.elo[team] = init
            self.last_season_seen[team] = season
        elif season > self.last_season_seen.get(team, season):
            # Seasonal mean reversion (15% toward competition mean)
            self.elo[team] = 0.85 * self.elo[team] + 0.15 * init
            self.att[team] *= 0.80
            self.defn[team] *= 0.80
            self.last_season_seen[team] = season
        return self.elo[team]

    def _team_form(self, team: str, n: int, home_only: bool | None = None) -> tuple[float, float]:
        games = [g for g in self.team_history[team] if g["is_league"]]
        if home_only is True:
            games = [g for g in games if g["was_home"]]
        elif home_only is False:
            games = [g for g in games if not g["was_home"]]
        recent = games[-n:]
        if not recent:
            return 1.35, 0.0
        return float(np.mean([g["pts"] for g in recent])), float(np.mean([g["gd"] for g in recent]))

    def _streaks(self, team: str) -> tuple[float, float]:
        games = [g for g in self.team_history[team] if g["is_league"]]
        ws = us = 0
        for g in reversed(games):
            if g["pts"] == 3:
                ws += 1
            else:
                break
        for g in reversed(games):
            if g["pts"] >= 1:
                us += 1
            else:
                break
        return float(ws), float(us)

    def _h2h(self, home: str, away: str, n: int = 8) -> tuple[float, float, float]:
        games = [g for g in self.team_history[home] if g["opp"] == away][-n:]
        if not games:
            return 0.5, 0.0, 0.0
        wr = (sum(1.0 for g in games if g["pts"] == 3) + 0.5 * sum(1.0 for g in games if g["pts"] == 1)) / len(games)
        return float(wr), float(np.mean([g["gd"] for g in games])), float(len(games))

    def _playstyle(self, team: str, key: str, n: int = 5) -> float:
        recent = self.team_history[team][-n:]
        return _mean_or_nan([g.get(key, np.nan) for g in recent])

    def _xi_metrics(
        self,
        team: str,
        xi_ids: list[str],
        kickoff: pd.Timestamp,
        xi_pos: dict[str, str] | None = None,
    ) -> dict[str, float]:
        m7_list, m14_list, m30_list, intl14_list, career_list = [], [], [], [], []
        g_p90, a_p90, sh_p90, sot_p90, yc_p90, rc_rate = [], [], [], [], [], []
        p_ppgs, p_elo_gds = [], []
        gk_saves, gk_conc = [], []

        cut7 = kickoff - pd.Timedelta(days=7)
        cut14 = kickoff - pd.Timedelta(days=14)
        cut30 = kickoff - pd.Timedelta(days=30)

        for pid in xi_ids:
            hist = self.player_hist.get(pid, [])
            career_list.append(float(sum(h["mins"] for h in hist)))
            m7_list.append(float(sum(h["mins"] for h in hist if h["kickoff"] >= cut7)))
            m14_list.append(float(sum(h["mins"] for h in hist if h["kickoff"] >= cut14)))
            m30_list.append(float(sum(h["mins"] for h in hist if h["kickoff"] >= cut30)))
            intl14_list.append(float(sum(h["mins"] for h in hist if h["kickoff"] >= cut14 and h["is_intl"])))

            recent = hist[-12:]
            rm = sum(h["mins"] for h in recent)
            denom = (rm + 270.0) / 90.0
            g_p90.append((sum(h["goals"] for h in recent) + 0.12 * 3.0) / denom)
            a_p90.append((sum(h["assists"] for h in recent) + 0.08 * 3.0) / denom)
            sh_p90.append((sum(h["shots"] for h in recent) + 1.0 * 3.0) / denom)
            sot_p90.append((sum(h["sot"] for h in recent) + 0.35 * 3.0) / denom)
            yc_p90.append((sum(h["yc"] for h in recent) + 0.18 * 3.0) / denom)
            rc_rate.append((sum(h["rc"] for h in recent) + 0.01 * 3.0) / denom)

            n_g = len(recent)
            p_ppgs.append((sum(h["team_pts"] for h in recent) + 5.0 * 1.35) / (n_g + 5.0))
            p_elo_gds.append(sum(h["elo_adj_gd"] for h in recent) / (n_g + 5.0))

            pg = (xi_pos or {}).get(pid) or self.player_positions.get(pid, "MID")
            if pg == "GK":
                gk_saves.append((sum(h["saves"] for h in recent) + 3.0 * 3.0) / denom)
                gk_conc.append((sum(h["conc"] for h in recent) + 1.4 * 3.0) / denom)

        ga_list = [g + a for g, a in zip(g_p90, a_p90)]
        ga_sum = float(sum(ga_list)) if ga_list else 0.0
        star_share = float(max(ga_list) / ga_sum) if ga_sum > 0 else 0.1

        prev = self.last_xi.get(team)
        stability = float(len(set(xi_ids) & prev) / max(len(xi_ids), 1)) if prev and xi_ids else 0.5

        pair_games, pair_ppgs, pair_gds, spine_games = [], [], [], []
        known_pairs = total_pairs = 0
        for p1, p2 in combinations(sorted(set(xi_ids)), 2):
            total_pairs += 1
            st = self.duo_stats.get((p1, p2))
            if st and st[0] > 0:
                g, _m, pts, gd = st
                known_pairs += 1
                pair_games.append(g)
                pair_ppgs.append((pts + 4.0 * 1.35) / (g + 4.0))
                pair_gds.append(gd / (g + 4.0))
            else:
                pair_games.append(0.0)
                pair_ppgs.append(1.35)
                pair_gds.append(0.0)
            pg1 = (xi_pos or {}).get(p1) or self.player_positions.get(p1, "MID")
            pg2 = (xi_pos or {}).get(p2) or self.player_positions.get(p2, "MID")
            if pg1 in ("GK", "DEF", "MID") and pg2 in ("GK", "DEF", "MID"):
                spine_games.append(st[0] if st else 0.0)

        return {
            "goals_p90": float(sum(g_p90)),
            "assists_p90": float(sum(a_p90)),
            "ga_p90": ga_sum,
            "shots_p90": float(sum(sh_p90)),
            "sot_p90": float(sum(sot_p90)),
            "career_mins": float(np.mean(career_list)) if career_list else 0.0,
            "mins_7d": float(sum(m7_list)),
            "mins_14d": float(sum(m14_list)),
            "mins_30d": float(sum(m30_list)),
            "max_mins_14d": float(max(m14_list)) if m14_list else 0.0,
            "intl_mins_14d": float(sum(intl14_list)),
            "stability": stability,
            "star_share": star_share,
            "gk_saves_p90": float(np.mean(gk_saves)) if gk_saves else 3.0,
            "gk_conceded_p90": float(np.mean(gk_conc)) if gk_conc else 1.4,
            "player_ppg": float(np.mean(p_ppgs)) if p_ppgs else 1.35,
            "player_elo_gd": float(np.mean(p_elo_gds)) if p_elo_gds else 0.0,
            "yellow_p90": float(sum(yc_p90)),
            "red_rate": float(sum(rc_rate)),
            "chem_familiarity": float(known_pairs / total_pairs) if total_pairs else 0.0,
            "chem_shared_games": float(np.mean(pair_games)) if pair_games else 0.0,
            "chem_ppg": float(np.mean(pair_ppgs)) if pair_ppgs else 1.35,
            "chem_gd": float(np.mean(pair_gds)) if pair_gds else 0.0,
            "chem_spine_games": float(np.mean(spine_games)) if spine_games else 0.0,
        }

    def _pvp_metrics(
        self,
        home_xi: list[str],
        away_xi: list[str],
        home_pos: dict[str, str] | None = None,
        away_pos: dict[str, str] | None = None,
    ) -> dict[str, float]:
        known = 0
        total = max(len(home_xi) * len(away_xi), 1)
        wrs, gds, att_def = [], [], []
        for hp in home_xi:
            hpg = (home_pos or {}).get(hp) or self.player_positions.get(hp, "MID")
            for ap in away_xi:
                apg = (away_pos or {}).get(ap) or self.player_positions.get(ap, "MID")
                st = self.pvp_stats.get((hp, ap))
                if st and st[0] > 0:
                    g, w, d, gd = st
                    known += 1
                    wrs.append((w + 0.5 * d + 1.5) / (g + 3.0))
                    gds_val = gd / (g + 3.0)
                    gds.append(gds_val)
                    if hpg in ("FWD", "MID") and apg in ("DEF", "GK"):
                        att_def.append(gds_val)
        return {
            "xi_pvp_known_pairs": float(known),
            "xi_pvp_known_ratio": float(known / total),
            "xi_pvp_win_rate_home": float(np.mean(wrs)) if wrs else 0.5,
            "xi_pvp_gd_edge_home": float(np.mean(gds)) if gds else 0.0,
            "xi_pvp_max_nemesis_home": float(max(gds)) if gds else 0.0,
            "xi_pvp_max_nemesis_away": float(-min(gds)) if gds else 0.0,
            "xi_pvp_att_vs_def_edge": float(np.mean(att_def)) if att_def else 0.0,
        }

    def extract_match_features(
        self,
        *,
        competition: str,
        home_slug: str,
        away_slug: str,
        kickoff: pd.Timestamp,
        season_year: int,
        home_xi: list[str] | None = None,
        away_xi: list[str] | None = None,
        home_pos: dict[str, str] | None = None,
        away_pos: dict[str, str] | None = None,
        home_formation: str | None = None,
        away_formation: str | None = None,
        referee: str | None = None,
    ) -> dict[str, float]:
        h, a = home_slug, away_slug
        eh = self._get_elo(h, competition, season_year)
        ea = self._get_elo(a, competition, season_year)
        elo_hp = 1.0 / (1.0 + 10.0 ** ((ea - (eh + self.home_adv)) / 400.0))

        # Online Poisson expected goals from Attack/Defense log-ratings
        att_h, def_h = self.att[h], self.defn[h]
        att_a, def_a = self.att[a], self.defn[a]
        exp_hg = math.exp(math.log(1.55) + att_h + def_a)
        exp_ag = math.exp(math.log(1.20) + att_a + def_h)
        pois_h, pois_d, pois_a = _poisson_hda(exp_hg, exp_ag)

        fp5h, fg5h = self._team_form(h, 5)
        fp5a, fg5a = self._team_form(a, 5)
        fp10h, _ = self._team_form(h, 10)
        fp10a, _ = self._team_form(a, 10)
        vh5, _ = self._team_form(h, 5, home_only=True)
        va5, _ = self._team_form(a, 5, home_only=False)
        wsh, ush = self._streaks(h)
        wsa, usa = self._streaks(a)
        h2h_wr, h2h_gd, h2h_n = self._h2h(h, a)

        # True cross-competition rest days & midweek cup/UCL flag
        rest_h = float(min((kickoff - self.last_played[h]).days, 21)) if h in self.last_played else 7.0
        rest_a = float(min((kickoff - self.last_played[a]).days, 21)) if a in self.last_played else 7.0
        midweek_h = 1.0 if h in self.last_cup_played and 0 < (kickoff - self.last_cup_played[h]).days <= 4 else 0.0
        midweek_a = 1.0 if a in self.last_cup_played and 0 < (kickoff - self.last_cup_played[a]).days <= 4 else 0.0

        # Live league table for (competition, season_year)
        league_teams = {
            t: st for (c, s, t), st in self.table.items()
            if c == competition and s == season_year and (st["played"] > 0 or t in (h, a))
        }
        league_teams.setdefault(h, self.table[(competition, season_year, h)])
        league_teams.setdefault(a, self.table[(competition, season_year, a)])
        standings = sorted(
            league_teams.items(),
            key=lambda kv: (kv[1]["pts"], kv[1]["gd"], -kv[1]["played"]),
            reverse=True,
        )
        rank = {t: i + 1 for i, (t, _) in enumerate(standings)}
        th = self.table[(competition, season_year, h)]
        ta = self.table[(competition, season_year, a)]
        ppg_h = (th["pts"] + 3.0 * 1.35) / (th["played"] + 3.0)
        ppg_a = (ta["pts"] + 3.0 * 1.35) / (ta["played"] + 3.0)
        gd_pg_h = th["gd"] / (th["played"] + 3.0)
        gd_pg_a = ta["gd"] / (ta["played"] + 3.0)
        md_norm = min(1.0, max(th["played"], ta["played"]) / 34.0)

        lhw_hist = self.league_hw[competition][-150:]
        lhw = float(np.mean(lhw_hist)) if len(lhw_hist) >= 20 else 0.45

        # Playstyle
        poss_h, poss_a = self._playstyle(h, "poss"), self._playstyle(a, "poss")
        pass_h, pass_a = self._playstyle(h, "pass_pct"), self._playstyle(a, "pass_pct")
        sh_f_h, sh_f_a = self._playstyle(h, "shots_for"), self._playstyle(a, "shots_for")
        sh_a_h, sh_a_a = self._playstyle(h, "shots_against"), self._playstyle(a, "shots_against")
        sot_f_h, sot_f_a = self._playstyle(h, "sot_for"), self._playstyle(a, "sot_for")
        sot_a_h, sot_a_a = self._playstyle(h, "sot_against"), self._playstyle(a, "sot_against")
        sot_rat_h = sot_f_h / (sot_f_h + sot_a_h + 1e-3) if np.isfinite(sot_f_h) and np.isfinite(sot_a_h) else np.nan
        sot_rat_a = sot_f_a / (sot_f_a + sot_a_a + 1e-3) if np.isfinite(sot_f_a) and np.isfinite(sot_a_a) else np.nan

        h_xi = home_xi or []
        a_xi = away_xi or []
        xm_h = self._xi_metrics(h, h_xi, kickoff, home_pos)
        xm_a = self._xi_metrics(a, a_xi, kickoff, away_pos)
        pvp = self._pvp_metrics(h_xi, a_xi, home_pos, away_pos)

        def _form_fam(team: str, form: str | None) -> float:
            rec = self.formation_hist[team][-10:]
            return float(sum(1 for f in rec if f == form) / len(rec)) if rec and form else 0.5

        ref = referee if isinstance(referee, str) and referee else None
        if ref and self.ref_stats[ref][0] > 0:
            rg, ry, rr, rhw = self.ref_stats[ref]
            ref_y = (ry + 3.0 * 4.0) / (rg + 3.0)
            ref_r = (rr + 3.0 * 0.15) / (rg + 3.0)
            ref_hw = (rhw + 3.0 * 0.45) / (rg + 3.0)
        else:
            rg, ref_y, ref_r, ref_hw = 0.0, 4.0, 0.15, 0.45

        return {
            # Elo & Poisson
            "elo_home": eh,
            "elo_away": ea,
            "elo_diff": eh - ea,
            "elo_home_prob": elo_hp,
            "att_home": att_h,
            "def_home": def_h,
            "att_away": att_a,
            "def_away": def_a,
            "exp_hg": exp_hg,
            "exp_ag": exp_ag,
            "exp_gd": exp_hg - exp_ag,
            "pois_p_home": pois_h,
            "pois_p_draw": pois_d,
            "pois_p_away": pois_a,
            # Form & Table
            "form_pts_home_5": fp5h,
            "form_pts_away_5": fp5a,
            "form_pts_diff_5": fp5h - fp5a,
            "form_gd_home_5": fg5h,
            "form_gd_away_5": fg5a,
            "form_pts_home_10": fp10h,
            "form_pts_away_10": fp10a,
            "form_pts_diff_10": fp10h - fp10a,
            "home_venue_ppg_5": vh5,
            "away_venue_ppg_5": va5,
            "venue_ppg_diff": vh5 - va5,
            "win_streak_home": wsh,
            "win_streak_away": wsa,
            "unbeaten_streak_home": ush,
            "unbeaten_streak_away": usa,
            "h2h_home_win_rate": h2h_wr,
            "h2h_home_gd": h2h_gd,
            "h2h_games": h2h_n,
            "rank_home": float(rank.get(h, 9)),
            "rank_away": float(rank.get(a, 9)),
            "rank_diff": float(rank.get(a, 9) - rank.get(h, 9)),
            "ppg_season_home": ppg_h,
            "ppg_season_away": ppg_a,
            "ppg_season_diff": ppg_h - ppg_a,
            "gd_pg_home": gd_pg_h,
            "gd_pg_away": gd_pg_a,
            "gd_pg_diff": gd_pg_h - gd_pg_a,
            "matchday_norm": md_norm,
            "is_bundesliga": 1.0 if competition == "ger.1" else 0.0,
            "league_home_win_rate": lhw,
            # Congestion & Cross-Comp Fatigue
            "rest_days_home": rest_h,
            "rest_days_away": rest_a,
            "rest_diff": rest_h - rest_a,
            "midweek_cup_home": midweek_h,
            "midweek_cup_away": midweek_a,
            "xi_mins_7d_home": xm_h["mins_7d"],
            "xi_mins_7d_away": xm_a["mins_7d"],
            "xi_mins_7d_diff": xm_h["mins_7d"] - xm_a["mins_7d"],
            "xi_mins_14d_home": xm_h["mins_14d"],
            "xi_mins_14d_away": xm_a["mins_14d"],
            "xi_mins_14d_diff": xm_h["mins_14d"] - xm_a["mins_14d"],
            "xi_mins_30d_home": xm_h["mins_30d"],
            "xi_mins_30d_away": xm_a["mins_30d"],
            "xi_max_mins_14d_home": xm_h["max_mins_14d"],
            "xi_max_mins_14d_away": xm_a["max_mins_14d"],
            "xi_intl_mins_14d_home": xm_h["intl_mins_14d"],
            "xi_intl_mins_14d_away": xm_a["intl_mins_14d"],
            "xi_intl_mins_14d_diff": xm_h["intl_mins_14d"] - xm_a["intl_mins_14d"],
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
            "sot_for_home_5": sot_f_h,
            "sot_for_away_5": sot_f_a,
            "sot_diff": sot_f_h - sot_f_a if np.isfinite(sot_f_h) and np.isfinite(sot_f_a) else np.nan,
            "sot_against_home_5": sot_a_h,
            "sot_against_away_5": sot_a_a,
            "sot_ratio_diff": sot_rat_h - sot_rat_a if np.isfinite(sot_rat_h) and np.isfinite(sot_rat_a) else np.nan,
            "corners_home_5": self._playstyle(h, "corners"),
            "corners_away_5": self._playstyle(a, "corners"),
            "tackles_home_5": self._playstyle(h, "tackles"),
            "tackles_away_5": self._playstyle(a, "tackles"),
            "interceptions_home_5": self._playstyle(h, "interceptions"),
            "interceptions_away_5": self._playstyle(a, "interceptions"),
            "saves_home_5": self._playstyle(h, "saves"),
            "saves_away_5": self._playstyle(a, "saves"),
            "fouls_home_5": self._playstyle(h, "fouls"),
            "fouls_away_5": self._playstyle(a, "fouls"),
            "yellows_team_home_5": self._playstyle(h, "yellows"),
            "yellows_team_away_5": self._playstyle(a, "yellows"),
            # XI Strength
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
            "xi_player_elo_gd_home": xm_h["player_elo_gd"],
            "xi_player_elo_gd_away": xm_a["player_elo_gd"],
            "xi_player_elo_gd_diff": xm_h["player_elo_gd"] - xm_a["player_elo_gd"],
            # Chemistry
            "xi_chem_familiarity_home": xm_h["chem_familiarity"],
            "xi_chem_familiarity_away": xm_a["chem_familiarity"],
            "xi_chem_familiarity_diff": xm_h["chem_familiarity"] - xm_a["chem_familiarity"],
            "xi_chem_shared_games_home": xm_h["chem_shared_games"],
            "xi_chem_shared_games_away": xm_a["chem_shared_games"],
            "xi_chem_shared_games_diff": xm_h["chem_shared_games"] - xm_a["chem_shared_games"],
            "xi_chem_ppg_home": xm_h["chem_ppg"],
            "xi_chem_ppg_away": xm_a["chem_ppg"],
            "xi_chem_ppg_diff": xm_h["chem_ppg"] - xm_a["chem_ppg"],
            "xi_chem_gd_home": xm_h["chem_gd"],
            "xi_chem_gd_away": xm_a["chem_gd"],
            "xi_chem_gd_diff": xm_h["chem_gd"] - xm_a["chem_gd"],
            "xi_chem_spine_games_home": xm_h["chem_spine_games"],
            "xi_chem_spine_games_away": xm_a["chem_spine_games"],
            # PvP
            **pvp,
            # Tactics & Referee
            "formation_fam_home": _form_fam(h, home_formation),
            "formation_fam_away": _form_fam(a, away_formation),
            "back3_home": _is_back3(home_formation),
            "back3_away": _is_back3(away_formation),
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
        }

    def update_after_match(self, match: pd.Series, apps: pd.DataFrame | None) -> None:
        comp = str(match["competition"])
        is_league = bool(match.get("is_league"))
        is_intl = bool(match.get("is_intl"))
        h, a = str(match["home_slug"]), str(match["away_slug"])
        hg, ag = int(match["home_goals"]), int(match["away_goals"])
        kickoff = pd.Timestamp(match["kickoff"])
        season = int(match["season_year"])

        eh = self._get_elo(h, comp, season)
        ea = self._get_elo(a, comp, season)
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + self.home_adv)) / 400.0))
        if hg > ag:
            score_h, ph, pa = 1.0, 3, 0
        elif hg < ag:
            score_h, ph, pa = 0.0, 0, 3
        else:
            score_h, ph, pa = 0.5, 1, 1

        # Margin-of-victory Elo multiplier
        gd_abs = abs(hg - ag)
        mov = 1.0 if gd_abs <= 1 else (1.5 if gd_abs == 2 else (1.75 + (gd_abs - 3) / 8.0))
        k_eff = self.elo_k * mov * (0.7 if not is_league else 1.0)
        self.elo[h] = eh + k_eff * (score_h - exp_h)
        self.elo[a] = ea + k_eff * ((1.0 - score_h) - (1.0 - exp_h))

        # Online gradient step for Poisson Attack/Defense ratings (club games only)
        if not is_intl:
            exp_hg = math.exp(math.log(1.55) + self.att[h] + self.defn[a])
            exp_ag = math.exp(math.log(1.20) + self.att[a] + self.defn[h])
            lr = 0.045
            err_h = max(-3.0, min(3.0, hg - exp_hg))
            err_a = max(-3.0, min(3.0, ag - exp_ag))
            self.att[h] = max(-1.2, min(1.2, self.att[h] + lr * err_h))
            self.defn[a] = max(-1.2, min(1.2, self.defn[a] + lr * err_h))
            self.att[a] = max(-1.2, min(1.2, self.att[a] + lr * err_a))
            self.defn[h] = max(-1.2, min(1.2, self.defn[h] + lr * err_a))

            def _rec(side: str, opp: str, pts: int, gd: int, was_home: bool) -> dict[str, Any]:
                other = "away" if side == "home" else "home"
                return {
                    "opp": opp, "pts": pts, "gd": gd, "was_home": was_home, "is_league": is_league,
                    "poss": _safe_float(match.get(f"{side}_possessionPct")),
                    "pass_pct": _safe_float(match.get(f"{side}_passPct")),
                    "shots_for": _safe_float(match.get(f"{side}_totalShots")),
                    "shots_against": _safe_float(match.get(f"{other}_totalShots")),
                    "sot_for": _safe_float(match.get(f"{side}_shotsOnTarget")),
                    "sot_against": _safe_float(match.get(f"{other}_shotsOnTarget")),
                    "corners": _safe_float(match.get(f"{side}_wonCorners")),
                    "tackles": _safe_float(match.get(f"{side}_totalTackles")),
                    "interceptions": _safe_float(match.get(f"{side}_interceptions")),
                    "saves": _safe_float(match.get(f"{side}_saves")),
                    "fouls": _safe_float(match.get(f"{side}_foulsCommitted")),
                    "yellows": _safe_float(match.get(f"{side}_yellowCards")),
                }

            self.team_history[h].append(_rec("home", a, ph, hg - ag, True))
            self.team_history[a].append(_rec("away", h, pa, ag - hg, False))
            self.last_played[h] = kickoff
            self.last_played[a] = kickoff
            if not is_league:
                self.last_cup_played[h] = kickoff
                self.last_cup_played[a] = kickoff
            else:
                self.table[(comp, season, h)]["pts"] += ph
                self.table[(comp, season, a)]["pts"] += pa
                self.table[(comp, season, h)]["gd"] += hg - ag
                self.table[(comp, season, a)]["gd"] += ag - hg
                self.table[(comp, season, h)]["played"] += 1
                self.table[(comp, season, a)]["played"] += 1
                self.league_hw[comp].append(1.0 if hg > ag else 0.0)

            if isinstance(match.get("home_formation"), str) and match["home_formation"]:
                self.formation_hist[h].append(match["home_formation"])
            if isinstance(match.get("away_formation"), str) and match["away_formation"]:
                self.formation_hist[a].append(match["away_formation"])

        # Referee
        ref = match.get("referee")
        if isinstance(ref, str) and ref:
            self.ref_stats[ref][0] += 1.0
            self.ref_stats[ref][1] += _safe_float(match.get("home_yellowCards"), 0.0) + _safe_float(match.get("away_yellowCards"), 0.0)
            self.ref_stats[ref][2] += _safe_float(match.get("home_redCards"), 0.0) + _safe_float(match.get("away_redCards"), 0.0)
            self.ref_stats[ref][3] += 1.0 if hg > ag else 0.0

        # Players, Chemistry & PvP across ALL 10 competitions (including internationals!)
        if apps is None or not len(apps):
            return

        home_played, away_played = [], []
        home_starters, away_starters = set(), set()

        for row in apps.itertuples(index=False):
            pid = str(row.player_id)
            mins = int(row.minutes_played or 0)
            if mins <= 0:
                continue
            side = row.side
            pts = ph if side == "home" else pa
            gd = (hg - ag) if side == "home" else (ag - hg)
            opp_elo = ea if side == "home" else eh
            tslug = h if side == "home" else a
            # Opponent-strength-adjusted GD (beating a 1700 Elo side counts more!)
            elo_adj_gd = float(gd) + (opp_elo - 1520.0) / 250.0

            self.player_names[pid] = str(row.player_name or pid)
            self.player_positions[pid] = str(row.position_group or "MID")
            if not is_intl:
                self.player_last_club[pid] = tslug

            self.player_hist[pid].append(
                {
                    "kickoff": kickoff,
                    "team": tslug,
                    "is_intl": is_intl,
                    "mins": mins,
                    "goals": float(row.goals or 0.0),
                    "assists": float(row.assists or 0.0),
                    "shots": float(row.shots or 0.0),
                    "sot": float(row.shots_on_target or 0.0),
                    "yc": float(row.yellow_cards or 0.0),
                    "rc": float(row.red_cards or 0.0),
                    "saves": float(row.saves or 0.0),
                    "conc": float(row.goals_conceded or 0.0),
                    "team_pts": float(pts),
                    "elo_adj_gd": elo_adj_gd,
                }
            )
            if side == "home":
                home_played.append((pid, mins))
                if bool(row.starter):
                    home_starters.add(pid)
            else:
                away_played.append((pid, mins))
                if bool(row.starter):
                    away_starters.add(pid)

        if not is_intl:
            if home_starters:
                self.last_xi[h] = home_starters
            if away_starters:
                self.last_xi[a] = away_starters

        for grp, pts, gd in ((home_played, ph, hg - ag), (away_played, pa, ag - hg)):
            active = [(pid, m) for pid, m in grp if m >= 20]
            for (p1, m1), (p2, m2) in combinations(sorted(active, key=lambda x: x[0]), 2):
                st = self.duo_stats[(p1, p2)]
                st[0] += 1.0
                st[1] += float(min(m1, m2))
                st[2] += float(pts)
                st[3] += float(gd)

        h_act = [pid for pid, m in home_played if m >= 20]
        a_act = [pid for pid, m in away_played if m >= 20]
        for hp in h_act:
            for ap in a_act:
                sh = self.pvp_stats[(hp, ap)]
                sa = self.pvp_stats[(ap, hp)]
                sh[0] += 1.0
                sa[0] += 1.0
                if hg > ag:
                    sh[1] += 1.0
                elif ag > hg:
                    sa[1] += 1.0
                else:
                    sh[2] += 1.0
                    sa[2] += 1.0
                sh[3] += float(hg - ag)
                sa[3] += float(ag - hg)


def build_global_feature_matrix(
    seasons: list[int] | None = None,
    incremental: bool = True,
    save: bool = True,
) -> tuple[pd.DataFrame, GlobalFootballState]:
    """Chronologically process all 10 competitions and emit league feature rows."""
    seasons = seasons or [2021, 2022, 2023, 2024, 2025, 2026]
    all_m, all_a = sync_all(seasons=seasons, incremental=incremental)

    apps_by_event = {eid: grp for eid, grp in all_a.groupby("espn_event_id")}
    state = GlobalFootballState()
    rows: list[dict[str, Any]] = []

    for _, m in all_m.iterrows():
        eid = str(m["espn_event_id"])
        m_apps = apps_by_event.get(eid)

        if bool(m["is_league"]):
            home_xi, away_xi = [], []
            home_pos, away_pos = {}, {}
            if m_apps is not None and len(m_apps):
                st_apps = m_apps[m_apps["starter"] == True]  # noqa: E712
                for p in st_apps.itertuples(index=False):
                    pid = str(p.player_id)
                    pg = str(p.position_group or "MID")
                    if p.side == "home":
                        home_xi.append(pid)
                        home_pos[pid] = pg
                    else:
                        away_xi.append(pid)
                        away_pos[pid] = pg

            feats = state.extract_match_features(
                competition=str(m["competition"]),
                home_slug=str(m["home_slug"]),
                away_slug=str(m["away_slug"]),
                kickoff=pd.Timestamp(m["kickoff"]),
                season_year=int(m["season_year"]),
                home_xi=home_xi,
                away_xi=away_xi,
                home_pos=home_pos,
                away_pos=away_pos,
                home_formation=m.get("home_formation"),
                away_formation=m.get("away_formation"),
                referee=m.get("referee"),
            )
            feats["espn_event_id"] = eid
            feats["competition"] = str(m["competition"])
            feats["season_year"] = int(m["season_year"])
            feats["kickoff"] = m["kickoff"]
            feats["home_slug"] = str(m["home_slug"])
            feats["away_slug"] = str(m["away_slug"])
            feats["home_goals"] = int(m["home_goals"])
            feats["away_goals"] = int(m["away_goals"])
            feats["result"] = str(m["result"])
            feats["y"] = {"H": 0, "D": 1, "A": 2}[str(m["result"])]
            feats["sample_weight"] = float(COMPETITIONS[str(m["competition"])]["train_weight"])
            rows.append(feats)

        # Update global state AFTER extracting features (all 10 comps!)
        state.update_after_match(m, m_apps)

    df = pd.DataFrame(rows)

    # Attach Bundesliga bookmaker odds from football-data.co.uk for market-blend evaluation
    try:
        fd_codes = [f"{str(y)[2:]}{str(y+1)[2:]}" for y in seasons]
        fd = load_fd_bl(codes=fd_codes)
        fd["kickoff_day"] = pd.to_datetime(fd["kickoff"], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
        df["kickoff_day"] = pd.to_datetime(df["kickoff"]).dt.normalize()

        fd_odds = fd[["kickoff_day", "home_slug", "away_slug", "AvgH", "AvgD", "AvgA", "PSH", "PSD", "PSA", "B365H", "B365D", "B365A"]].copy()
        fd_odds["competition"] = "ger.1"
        df = df.merge(fd_odds, on=["competition", "kickoff_day", "home_slug", "away_slug"], how="left")
        df = df.drop(columns=["kickoff_day"], errors="ignore")

        oh = df["AvgH"].fillna(df["PSH"]).fillna(df["B365H"])
        od = df["AvgD"].fillna(df["PSD"]).fillna(df["B365D"])
        oa = df["AvgA"].fillna(df["PSA"]).fillna(df["B365A"])
        ih, id_, ia = 1.0 / oh, 1.0 / od, 1.0 / oa
        s = ih + id_ + ia
        df["imp_home"] = ih / s
        df["imp_draw"] = id_ / s
        df["imp_away"] = ia / s
    except Exception as e:
        print(f"[global_features] Note: odds attach skipped: {e}")

    if save:
        df.to_parquet(PROCESSED / "global_features.parquet", index=False)
        # Also export Bundesliga-only slice to dataset/
        bl = df[df["competition"] == "ger.1"].copy()
        bl.to_parquet(DATASET_DIR / "bundesliga_global_features.parquet", index=False)
    return df, state


if __name__ == "__main__":
    df, st = build_global_feature_matrix()
    print(f"Global features: {df.shape} | Bundesliga rows: {(df['competition'] == 'ger.1').sum()}")
    print(f"Players={len(st.player_hist)}, Duos={len(st.duo_stats)}, PvP={len(st.pvp_stats)}")
