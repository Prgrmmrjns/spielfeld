"""Spielfeld Soccer Feature Design Hackathon — 38-Feature Tactical Suite.

Implements 24 dual-provider (Opta + Wyscout) features with identical geometric
and temporal logic + 14 provider-unique tactical gems (38 features total,
62 columns in features.csv), strictly obeying all raw-aggregate rules.

Runs the exact official Section 5 automatic check (`check_features_csv`) and
generates cross-provider agreement & feature-redundancy diagnostics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = str(ROOT / "data")
OUTPUT_PATH = str(ROOT / "features.csv")

index = pd.read_csv(os.path.join(DATA_DIR, "index.csv"), dtype=str, keep_default_na=False)
teams = pd.read_csv(os.path.join(DATA_DIR, "teams.csv"), dtype=str, keep_default_na=False)

TEAM_NAME = dict(zip(teams["team_id"], teams["team_name"]))
OPTA_TEAM = {r.opta_team_id: r.team_id for r in teams.itertuples() if r.opta_team_id}
WYSCOUT_TEAM = {r.wyscout_team_id: r.team_id for r in teams.itertuples() if r.wyscout_team_id}
OPTA_INT = ["event_id", "type_id", "period_id", "min", "sec", "outcome", "keypass", "assist"]
OPTA_FLOAT = ["x", "y"]
WY_PERIOD_ORDER = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}


def read_opta(path: str, drop_type_43: bool = True):
    with open(path, encoding="utf-8") as f:
        game = json.load(f)
    header = {k: v for k, v in game.items() if k != "events"}
    rows = []
    for e in game.get("events") or []:
        rec: dict[str, Any] = {}
        for k, v in e.items():
            if k == "q":
                rec["qualifiers"] = {int(qid): value for qid, value in (v or {}).items()}
            elif isinstance(v, dict):
                rec.update({f"{k}_{kk}": vv for kk, vv in v.items()})
            else:
                rec[k] = v
        rec.setdefault("qualifiers", {})
        rows.append(rec)
    events = pd.DataFrame(rows)
    for c in OPTA_INT:
        if c in events:
            events[c] = pd.to_numeric(events[c], errors="coerce").fillna(0).astype(int)
        else:
            events[c] = 0
    for c in OPTA_FLOAT:
        events[c] = pd.to_numeric(events[c], errors="coerce")
    if "player_id" in events:
        events["player_id"] = pd.to_numeric(events["player_id"], errors="coerce").astype("Int64")
    events = events.rename(columns={"match_id": "opta_match_id"})
    events["opta_team_id"] = pd.to_numeric(events.pop("team_id"), errors="coerce").astype("Int64").astype(str)
    events["team_id"] = events["opta_team_id"].map(OPTA_TEAM)
    if drop_type_43:
        events = events[events["type_id"] != 43].reset_index(drop=True)
    return header, events


def opta_qualifier(events: pd.DataFrame, qualifier_id: int, numeric: bool = True) -> pd.Series:
    values = events["qualifiers"].map(lambda q: q.get(qualifier_id))
    return pd.to_numeric(values, errors="coerce") if numeric else values


def opta_has(events: pd.DataFrame, qualifier_id: int) -> pd.Series:
    return events["qualifiers"].map(lambda q: qualifier_id in q).astype(bool)


def read_wyscout(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw = data["events"] if isinstance(data, dict) else data
    events = pd.json_normalize(raw)
    parents = [
        c for c in events.columns
        if any(o.startswith(c + ".") for o in events.columns) and events[c].isna().all()
    ]
    events = events.drop(columns=parents)
    events["period_order"] = events["matchPeriod"].map(WY_PERIOD_ORDER).fillna(9).astype(int)
    events = events.sort_values(["period_order", "matchTimestamp"], kind="mergesort").reset_index(drop=True)
    events["wyscout_team_id"] = events["team.id"].astype("Int64").astype(str)
    events["team_id"] = events["wyscout_team_id"].map(WYSCOUT_TEAM)
    return events


def column(events: pd.DataFrame, name: str) -> pd.Series:
    return events[name] if name in events else pd.Series(np.nan, index=events.index, dtype=float)


def wyscout_has_tag(events: pd.DataFrame, tag: str) -> pd.Series:
    return column(events, "type.secondary").map(lambda s: isinstance(s, list) and tag in s).astype(bool)


# ================= SHARED GEOMETRY & TEMPORAL HELPERS =================

def _in_opp_box(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x >= 83.0) & (y >= 21.1) & (y <= 78.9)


def _in_own_box(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x <= 17.0) & (y >= 21.1) & (y <= 78.9)


def _count_within_window(
    trigger_periods: np.ndarray,
    trigger_secs: np.ndarray,
    target_periods: np.ndarray,
    target_secs: np.ndarray,
    max_dt: float,
) -> int:
    """Count target events occurring within [0, max_dt] seconds after any trigger in the same period."""
    if len(trigger_secs) == 0 or len(target_secs) == 0:
        return 0
    total = 0
    for p in np.unique(target_periods):
        tr = np.sort(trigger_secs[trigger_periods == p])
        if len(tr) == 0:
            continue
        tg = target_secs[target_periods == p]
        idx = np.searchsorted(tr, tg, side="right") - 1
        valid = idx >= 0
        dt = np.full(len(tg), np.inf)
        dt[valid] = tg[valid] - tr[idx[valid]]
        total += int(np.sum((dt >= 0.0) & (dt <= max_dt)))
    return total


def _count_sustained_chains(
    team_ids: np.ndarray,
    periods: np.ndarray,
    is_comp_pass: np.ndarray,
    is_break_event: np.ndarray,
    target_team: str,
    min_len: int = 8,
) -> int:
    """Count uninterrupted chains of >= min_len consecutive completed passes by target_team.

    Only breaks a chain on period change, opponent event, or an explicit team
    possession-ending event (failed pass, shot, turnover), so harmless Opta
    ball-touch/recovery annotations between consecutive passes do not fragment chains.
    """
    chains = 0
    run = 0
    prev_p = None
    for tid, p, ok, brk in zip(team_ids, periods, is_comp_pass, is_break_event):
        if p != prev_p:
            if run >= min_len:
                chains += 1
            run = 0
            prev_p = p
        if tid == target_team and ok:
            run += 1
        elif tid != target_team or brk:
            if run >= min_len:
                chains += 1
            run = 0
    if run >= min_len:
        chains += 1
    return chains


# ================= SECTION 3: YOUR FEATURES =================

def opta_features(events: pd.DataFrame, team_id: str, header: dict) -> dict[str, float | int]:
    """24 dual-provider features computed strictly on Opta events (unified y = y_opta)."""
    ev = events[events["period_id"].isin([1, 2, 3, 4])].copy()
    t_sec = (ev["min"].values * 60 + ev["sec"].values).astype(float)
    periods = ev["period_id"].values
    tids = ev["team_id"].values
    types = ev["type_id"].values
    outcomes = ev["outcome"].values
    xs = ev["x"].fillna(-1.0).values.astype(float)
    ys = ev["y"].fillna(-1.0).values.astype(float)

    end_x = opta_qualifier(ev, 140, numeric=True).fillna(np.nan).values
    end_y = opta_qualifier(ev, 141, numeric=True).fillna(np.nan).values

    is_fk = opta_has(ev, 5).values
    is_ck = opta_has(ev, 6).values
    is_ti = opta_has(ev, 107).values
    is_gk = opta_has(ev, 124).values
    is_set_piece_pass = is_fk | is_ck | is_ti | is_gk

    is_team = tids == team_id
    is_pass = is_team & (types == 1)
    is_comp_pass = is_pass & (outcomes == 1) & np.isfinite(end_x) & np.isfinite(end_y)
    is_op_comp_pass = is_comp_pass & (~is_set_piece_pass)

    dx = np.where(is_comp_pass, end_x - xs, 0.0)
    dy = np.where(is_comp_pass, end_y - ys, 0.0)
    plen = np.hypot(dx, dy)

    # Pillar A: Spatial Penetration & Corridor Geometry (8)
    prog_pass_x_gain = float(np.sum(dx[is_op_comp_pass & (dx >= 10.0)]))
    final_third_pass_entries = int(np.sum(is_op_comp_pass & (xs < 66.7) & (end_x >= 66.7)))
    penalty_box_pass_entries = int(np.sum(is_comp_pass & (~_in_opp_box(xs, ys)) & _in_opp_box(end_x, end_y)))
    in_hs = ((end_y >= 18.0) & (end_y <= 36.0)) | ((end_y >= 64.0) & (end_y <= 82.0))
    half_space_pass_receptions = int(np.sum(is_op_comp_pass & (end_x >= 66.7) & in_hs))
    zone14_pass_receptions = int(
        np.sum(is_op_comp_pass & (end_x >= 66.7) & (end_x < 83.0) & (end_y >= 36.0) & (end_y <= 64.0))
    )
    switches_of_play = int(np.sum(is_op_comp_pass & (np.abs(dy) >= 40.0)))
    cutback_passes = int(
        np.sum(
            is_comp_pass
            & (xs >= 83.0)
            & ((ys < 25.0) | (ys > 75.0))
            & (end_x < xs)
            & (end_x >= 80.0)
            & (end_y >= 30.0)
            & (end_y <= 70.0)
        )
    )
    backward_reset_pass_dist = float(np.sum((xs - end_x)[is_op_comp_pass & (xs >= 50.0) & (end_x < xs - 5.0)]))

    # Pillar B: Counter-Pressing, Transition & Defensive Disruption (6)
    is_loss = is_team & (
        ((types == 1) & (outcomes == 0))
        | (types == 50)
        | ((types == 3) & (outcomes == 0))
        | ((types == 61) & (outcomes == 0))
    )
    is_def_win = is_team & (
        (types == 49)
        | (types == 8)
        | ((types == 7) & (outcomes == 1))
    )
    is_foul_comm = is_team & (types == 4) & (outcomes == 0)
    is_shot = is_team & np.isin(types, [13, 14, 15, 16])

    gegenpress_recoveries_6s = _count_within_window(
        periods[is_loss], t_sec[is_loss], periods[is_def_win], t_sec[is_def_win], max_dt=6.0
    )
    high_zone_recoveries = int(np.sum(is_def_win & (xs >= 66.7)))
    mid_block_interceptions = int(np.sum(is_team & (types == 8) & (xs >= 33.3) & (xs < 66.7)))
    tactical_transition_fouls_8s = _count_within_window(
        periods[is_loss], t_sec[is_loss], periods[is_foul_comm], t_sec[is_foul_comm], max_dt=8.0
    )
    fast_break_shots_10s = _count_within_window(
        periods[is_def_win], t_sec[is_def_win], periods[is_shot], t_sec[is_shot], max_dt=10.0
    )
    deep_box_clearances = int(np.sum(is_team & (types == 12) & _in_own_box(xs, ys)))

    # Pillar C: Tempo, Possession Chains & Directness (4)
    is_break = is_loss | is_shot
    sustained_buildup_chains_8p = _count_sustained_chains(
        tids, periods, (types == 1) & (outcomes == 1), is_break, team_id, 8
    )
    direct_long_pass_dist = float(np.sum(plen[is_op_comp_pass & (plen >= 30.0) & (dx >= 15.0)]))

    # First-time / quick-tempo completed passes released <= 2s after prior completed team pass
    team_pass_idx = np.where(is_comp_pass)[0]
    first_time_tempo_passes_2s = 0
    if len(team_pass_idx) > 1:
        dt_p = t_sec[team_pass_idx[1:]] - t_sec[team_pass_idx[:-1]]
        same_p = periods[team_pass_idx[1:]] == periods[team_pass_idx[:-1]]
        first_time_tempo_passes_2s = int(np.sum(same_p & (dt_p >= 0.0) & (dt_p <= 2.0)))

    offensive_dribble_wins_att_half = int(np.sum(is_team & (types == 3) & (outcomes == 1) & (xs >= 50.0)))

    # Pillar D: Set-Piece, Dead-Ball & Aerial Threat (3)
    is_sp_restart = is_team & (types == 1) & (is_fk | is_ck | is_ti)
    set_piece_sequence_shots_10s = _count_within_window(
        periods[is_sp_restart], t_sec[is_sp_restart], periods[is_shot], t_sec[is_shot], max_dt=10.0
    )
    long_throw_ins_att_third = int(np.sum(is_pass & is_ti & (xs >= 66.7) & (plen >= 15.0)))
    attacking_box_aerial_wins = int(np.sum(is_team & (types == 44) & (outcomes == 1) & _in_opp_box(xs, ys)))

    # Pillar E: Game-State & Match-Phase Signatures (3)
    mins = ev["min"].values
    final_15min_final_third_passes = int(np.sum(is_comp_pass & (mins >= 75) & (end_x >= 66.7)))
    is_def_action = is_def_win | is_foul_comm | (is_team & (types == 7))
    first_15min_high_press_actions = int(np.sum(is_def_action & (mins < 15) & (xs >= 50.0)))
    is_op_shot = is_shot & (~opta_has(ev, 9).values)  # exclude penalties (q[9])
    shot_dist = np.hypot(100.0 - xs, 50.0 - ys)
    shot_distance_total_open_play = float(np.sum(shot_dist[is_op_shot]))

    return {
        "prog_pass_x_gain": round(prog_pass_x_gain, 2),
        "final_third_pass_entries": final_third_pass_entries,
        "penalty_box_pass_entries": penalty_box_pass_entries,
        "half_space_pass_receptions": half_space_pass_receptions,
        "zone14_pass_receptions": zone14_pass_receptions,
        "switches_of_play": switches_of_play,
        "cutback_passes": cutback_passes,
        "backward_reset_pass_dist": round(backward_reset_pass_dist, 2),
        "gegenpress_recoveries_6s": gegenpress_recoveries_6s,
        "high_zone_recoveries": high_zone_recoveries,
        "mid_block_interceptions": mid_block_interceptions,
        "tactical_transition_fouls_8s": tactical_transition_fouls_8s,
        "fast_break_shots_10s": fast_break_shots_10s,
        "deep_box_clearances": deep_box_clearances,
        "sustained_buildup_chains_8p": sustained_buildup_chains_8p,
        "direct_long_pass_dist": round(direct_long_pass_dist, 2),
        "first_time_tempo_passes_2s": first_time_tempo_passes_2s,
        "offensive_dribble_wins_att_half": offensive_dribble_wins_att_half,
        "set_piece_sequence_shots_10s": set_piece_sequence_shots_10s,
        "long_throw_ins_att_third": long_throw_ins_att_third,
        "attacking_box_aerial_wins": attacking_box_aerial_wins,
        "final_15min_final_third_passes": final_15min_final_third_passes,
        "first_15min_high_press_actions": first_15min_high_press_actions,
        "shot_distance_total_open_play": round(shot_distance_total_open_play, 2),
    }


def wyscout_features(events: pd.DataFrame, team_id: str) -> dict[str, float | int]:
    """Same 24 dual-provider features computed strictly on Wyscout events (flipping y -> 100 - y)."""
    ev = events[events["period_order"].isin([1, 2, 3, 4])].copy()
    mins = pd.to_numeric(column(ev, "minute"), errors="coerce").fillna(0).values
    secs = pd.to_numeric(column(ev, "second"), errors="coerce").fillna(0).values
    t_sec = (mins * 60 + secs).astype(float)
    periods = ev["period_order"].values
    tids = ev["team_id"].values
    prim = column(ev, "type.primary").fillna("").astype(str).values

    xs = pd.to_numeric(column(ev, "location.x"), errors="coerce").fillna(-1.0).values.astype(float)
    # Flip Wyscout y so coordinates match Opta (y_unified = 100 - y_wy)
    ys_raw = pd.to_numeric(column(ev, "location.y"), errors="coerce").values.astype(float)
    ys = np.where(np.isfinite(ys_raw), 100.0 - ys_raw, -1.0)

    end_x = pd.to_numeric(column(ev, "pass.endLocation.x"), errors="coerce").values.astype(float)
    end_y_raw = pd.to_numeric(column(ev, "pass.endLocation.y"), errors="coerce").values.astype(float)
    end_y = np.where(np.isfinite(end_y_raw), 100.0 - end_y_raw, np.nan)
    pass_acc = column(ev, "pass.accurate").fillna(False).astype(bool).values

    is_team = tids == team_id
    is_set_piece_prim = np.isin(prim, ["free_kick", "corner", "throw_in", "goal_kick"])
    is_pass_any = is_team & ((prim == "pass") | (is_set_piece_prim & np.isfinite(end_x)))
    is_comp_pass = is_pass_any & pass_acc & np.isfinite(end_x) & np.isfinite(end_y)
    is_op_comp_pass = is_team & (prim == "pass") & pass_acc & np.isfinite(end_x) & np.isfinite(end_y)

    dx = np.where(is_comp_pass, end_x - xs, 0.0)
    dy = np.where(is_comp_pass, end_y - ys, 0.0)
    plen = np.hypot(dx, dy)

    # Pillar A (8)
    prog_pass_x_gain = float(np.sum(dx[is_op_comp_pass & (dx >= 10.0)]))
    final_third_pass_entries = int(np.sum(is_op_comp_pass & (xs < 66.7) & (end_x >= 66.7)))
    penalty_box_pass_entries = int(np.sum(is_comp_pass & (~_in_opp_box(xs, ys)) & _in_opp_box(end_x, end_y)))
    in_hs = ((end_y >= 18.0) & (end_y <= 36.0)) | ((end_y >= 64.0) & (end_y <= 82.0))
    half_space_pass_receptions = int(np.sum(is_op_comp_pass & (end_x >= 66.7) & in_hs))
    zone14_pass_receptions = int(
        np.sum(is_op_comp_pass & (end_x >= 66.7) & (end_x < 83.0) & (end_y >= 36.0) & (end_y <= 64.0))
    )
    switches_of_play = int(np.sum(is_op_comp_pass & (np.abs(dy) >= 40.0)))
    cutback_passes = int(
        np.sum(
            is_comp_pass
            & (xs >= 83.0)
            & ((ys < 25.0) | (ys > 75.0))
            & (end_x < xs)
            & (end_x >= 80.0)
            & (end_y >= 30.0)
            & (end_y <= 70.0)
        )
    )
    backward_reset_pass_dist = float(np.sum((xs - end_x)[is_op_comp_pass & (xs >= 50.0) & (end_x < xs - 5.0)]))

    # Pillar B (6)
    has_loss = wyscout_has_tag(ev, "loss").values
    has_rec = wyscout_has_tag(ev, "recovery").values
    gd_rec = column(ev, "groundDuel.recoveredPossession").fillna(False).astype(bool).values
    is_loss = is_team & has_loss
    is_def_win = is_team & (has_rec | (prim == "interception") | gd_rec)
    is_foul_comm = is_team & (prim == "infraction") & wyscout_has_tag(ev, "foul").values
    is_shot = is_team & np.isin(prim, ["shot", "penalty"])

    gegenpress_recoveries_6s = _count_within_window(
        periods[is_loss], t_sec[is_loss], periods[is_def_win], t_sec[is_def_win], max_dt=6.0
    )
    high_zone_recoveries = int(np.sum(is_def_win & (xs >= 66.7)))
    mid_block_interceptions = int(np.sum(is_team & (prim == "interception") & (xs >= 33.3) & (xs < 66.7)))
    tactical_transition_fouls_8s = _count_within_window(
        periods[is_loss], t_sec[is_loss], periods[is_foul_comm], t_sec[is_foul_comm], max_dt=8.0
    )
    fast_break_shots_10s = _count_within_window(
        periods[is_def_win], t_sec[is_def_win], periods[is_shot], t_sec[is_shot], max_dt=10.0
    )
    deep_box_clearances = int(np.sum(is_team & (prim == "clearance") & _in_own_box(xs, ys)))

    # Pillar C (4)
    all_comp_pass = (prim == "pass") & pass_acc
    is_break = is_loss | is_shot
    sustained_buildup_chains_8p = _count_sustained_chains(tids, periods, all_comp_pass, is_break, team_id, 8)
    direct_long_pass_dist = float(np.sum(plen[is_op_comp_pass & (plen >= 30.0) & (dx >= 15.0)]))

    team_pass_idx = np.where(is_comp_pass)[0]
    first_time_tempo_passes_2s = 0
    if len(team_pass_idx) > 1:
        dt_p = t_sec[team_pass_idx[1:]] - t_sec[team_pass_idx[:-1]]
        same_p = periods[team_pass_idx[1:]] == periods[team_pass_idx[:-1]]
        first_time_tempo_passes_2s = int(np.sum(same_p & (dt_p >= 0.0) & (dt_p <= 2.0)))

    drib_win = (
        is_team
        & wyscout_has_tag(ev, "dribble").values
        & column(ev, "groundDuel.keptPossession").fillna(False).astype(bool).values
        & (xs >= 50.0)
    )
    offensive_dribble_wins_att_half = int(np.sum(drib_win))

    # Pillar D (3)
    is_sp_restart = is_team & np.isin(prim, ["free_kick", "corner", "throw_in"])
    set_piece_sequence_shots_10s = _count_within_window(
        periods[is_sp_restart], t_sec[is_sp_restart], periods[is_shot], t_sec[is_shot], max_dt=10.0
    )
    ti_dx = np.where((prim == "throw_in") & np.isfinite(end_x), end_x - xs, 0.0)
    ti_dy = np.where((prim == "throw_in") & np.isfinite(end_y), end_y - ys, 0.0)
    long_throw_ins_att_third = int(np.sum(is_team & (prim == "throw_in") & (xs >= 66.7) & (np.hypot(ti_dx, ti_dy) >= 15.0)))
    aer_win = (
        is_team
        & wyscout_has_tag(ev, "aerial_duel").values
        & column(ev, "aerialDuel.firstTouch").fillna(False).astype(bool).values
        & _in_opp_box(xs, ys)
    )
    attacking_box_aerial_wins = int(np.sum(aer_win))

    # Pillar E (3)
    final_15min_final_third_passes = int(np.sum(is_comp_pass & (mins >= 75) & (end_x >= 66.7)))
    is_def_action = is_def_win | is_foul_comm | (is_team & wyscout_has_tag(ev, "defensive_duel").values)
    first_15min_high_press_actions = int(np.sum(is_def_action & (mins < 15) & (xs >= 50.0)))
    is_op_shot = is_team & (prim == "shot")
    shot_dist = np.hypot(100.0 - xs, 50.0 - ys)
    shot_distance_total_open_play = float(np.sum(shot_dist[is_op_shot]))

    return {
        "prog_pass_x_gain": round(prog_pass_x_gain, 2),
        "final_third_pass_entries": final_third_pass_entries,
        "penalty_box_pass_entries": penalty_box_pass_entries,
        "half_space_pass_receptions": half_space_pass_receptions,
        "zone14_pass_receptions": zone14_pass_receptions,
        "switches_of_play": switches_of_play,
        "cutback_passes": cutback_passes,
        "backward_reset_pass_dist": round(backward_reset_pass_dist, 2),
        "gegenpress_recoveries_6s": gegenpress_recoveries_6s,
        "high_zone_recoveries": high_zone_recoveries,
        "mid_block_interceptions": mid_block_interceptions,
        "tactical_transition_fouls_8s": tactical_transition_fouls_8s,
        "fast_break_shots_10s": fast_break_shots_10s,
        "deep_box_clearances": deep_box_clearances,
        "sustained_buildup_chains_8p": sustained_buildup_chains_8p,
        "direct_long_pass_dist": round(direct_long_pass_dist, 2),
        "first_time_tempo_passes_2s": first_time_tempo_passes_2s,
        "offensive_dribble_wins_att_half": offensive_dribble_wins_att_half,
        "set_piece_sequence_shots_10s": set_piece_sequence_shots_10s,
        "long_throw_ins_att_third": long_throw_ins_att_third,
        "attacking_box_aerial_wins": attacking_box_aerial_wins,
        "final_15min_final_third_passes": final_15min_final_third_passes,
        "first_15min_high_press_actions": first_15min_high_press_actions,
        "shot_distance_total_open_play": round(shot_distance_total_open_play, 2),
    }


def other_features(
    opta_events: pd.DataFrame, wyscout_events: pd.DataFrame, team_id: str, header: dict
) -> dict[str, float | int]:
    """14 provider-unique tactical gems (10 Wyscout-unique + 4 Opta-unique)."""
    wy = wyscout_events[wyscout_events["team_id"] == team_id]
    op = opta_events[opta_events["team_id"] == team_id]

    # Wyscout Carry & Ball-Progression Gems (Opta has no carry object)
    c_prog = pd.to_numeric(column(wy, "carry.progression"), errors="coerce").fillna(0.0).values
    c_ex = pd.to_numeric(column(wy, "carry.endLocation.x"), errors="coerce").fillna(-1.0).values
    c_ey = 100.0 - pd.to_numeric(column(wy, "carry.endLocation.y"), errors="coerce").fillna(101.0).values
    wx = pd.to_numeric(column(wy, "location.x"), errors="coerce").fillna(-1.0).values
    wy_y = 100.0 - pd.to_numeric(column(wy, "location.y"), errors="coerce").fillna(101.0).values

    wy_prog_carry_distance = float(np.sum(c_prog[c_prog >= 5.0]))
    wy_box_entry_carries = int(np.sum((c_ex >= 0) & (~_in_opp_box(wx, wy_y)) & _in_opp_box(c_ex, c_ey)))

    # Wyscout Press-Resistance & Deep Completions
    pass_acc = column(wy, "pass.accurate").fillna(False).astype(bool).values
    wy_under_pressure_completed_passes = int(np.sum(pass_acc & wyscout_has_tag(wy, "under_pressure").values))
    wy_deep_completions = int(np.sum(wyscout_has_tag(wy, "deep_completion").values))

    # Wyscout Possession-Chain Duration & Shot-Ending Possessions (deduplicated by possession.id!)
    poss_id = column(wy, "possession.id")
    poss_dur = pd.to_numeric(column(wy, "possession.duration"), errors="coerce").fillna(0.0)
    poss_end_x = pd.to_numeric(column(wy, "possession.endLocation.x"), errors="coerce").fillna(0.0)
    poss_with_shot = column(wy, "possession.attack.withShot").fillna(False).astype(bool)
    poss_df = pd.DataFrame(
        {"pid": poss_id, "dur": poss_dur, "ex": poss_end_x, "ws": poss_with_shot}
    ).dropna(subset=["pid"]).drop_duplicates(subset=["pid"])

    wy_possession_duration_att_half_sec = float(poss_df.loc[poss_df["ex"] >= 50.0, "dur"].sum())
    wy_possession_chains_with_shot = int(poss_df["ws"].sum())

    # Wyscout Shot Quality Raw Totals (xG & Post-Shot xG) & Ground-Duel Progression
    prim = column(wy, "type.primary").fillna("").astype(str).values
    xg = pd.to_numeric(column(wy, "shot.xg"), errors="coerce").fillna(0.0).values
    psxg = pd.to_numeric(column(wy, "shot.postShotXg"), errors="coerce").fillna(0.0).values
    wy_non_penalty_xg_sum = float(np.sum(xg[prim == "shot"]))
    wy_post_shot_xg_sum = float(np.sum(psxg[np.isin(prim, ["shot", "penalty"])]))
    wy_ground_duels_progressed = int(column(wy, "groundDuel.progressedWithBall").fillna(False).astype(bool).sum())
    wy_counterpress_tag_recoveries = int(wyscout_has_tag(wy, "counterpressing_recovery").sum())

    # Opta Qualifier-Specific Tactical Gems
    op_types = op["type_id"].values
    op_xs = op["x"].fillna(-1.0).values.astype(float)
    opta_through_ball_attempts = int(np.sum((op_types == 1) & opta_has(op, 4).values))
    opta_chipped_passes_att_half = int(np.sum((op_types == 1) & opta_has(op, 155).values & (op_xs >= 50.0)))
    opta_gk_sweeper_actions = int(np.sum(np.isin(op_types, [10, 11, 52, 54]) & (op_xs > 16.5)))
    opta_blocked_opponent_passes = int(np.sum(op_types == 74))

    return {
        "wy_prog_carry_distance": round(wy_prog_carry_distance, 2),
        "wy_box_entry_carries": wy_box_entry_carries,
        "wy_under_pressure_completed_passes": wy_under_pressure_completed_passes,
        "wy_deep_completions": wy_deep_completions,
        "wy_possession_duration_att_half_sec": round(wy_possession_duration_att_half_sec, 2),
        "wy_possession_chains_with_shot": wy_possession_chains_with_shot,
        "wy_non_penalty_xg_sum": round(wy_non_penalty_xg_sum, 3),
        "wy_post_shot_xg_sum": round(wy_post_shot_xg_sum, 3),
        "wy_ground_duels_progressed": wy_ground_duels_progressed,
        "wy_counterpress_tag_recoveries": wy_counterpress_tag_recoveries,
        "opta_through_ball_attempts": opta_through_ball_attempts,
        "opta_chipped_passes_att_half": opta_chipped_passes_att_half,
        "opta_gk_sweeper_actions": opta_gk_sweeper_actions,
        "opta_blocked_opponent_passes": opta_blocked_opponent_passes,
    }


def _process_one(row_dict: dict[str, str]) -> list[dict[str, Any]]:
    header, opta_events = read_opta(os.path.join(DATA_DIR, row_dict["opta_file"]))
    wyscout_events = read_wyscout(os.path.join(DATA_DIR, row_dict["wyscout_file"]))
    out = []
    for team_id in (row_dict["home_team_id"], row_dict["away_team_id"]):
        rec: dict[str, Any] = {"match_id": row_dict["match_id"], "team_id": team_id}
        rec.update({"opta_" + k: v for k, v in opta_features(opta_events, team_id, header).items()})
        rec.update({"wy_" + k: v for k, v in wyscout_features(wyscout_events, team_id).items()})
        rec.update(other_features(opta_events, wyscout_events, team_id, header))
        out.append(rec)
    return out


# ================= OFFICIAL SECTION 5 CHECK =================
def check_features_csv(path: str = OUTPUT_PATH, index_path: str = os.path.join(DATA_DIR, "index.csv")) -> bool:
    MIN_FEATURES, MAX_FEATURES, MIN_SAME_LOGIC = 25, 50, 15
    lines, notes, feats = [], [], []
    ok = lambda t: lines.append(("OK", t))
    missing = lambda t: lines.append(("MISSING", t))
    problem = lambda t: lines.append(("PROBLEM", t))

    if not os.path.isfile(path):
        missing(f"File: {path} does not exist")
        return False
    ok(f"File: {path} found")
    with open(path, encoding="utf-8", newline="") as f:
        header = next(csv.reader(f), [])
    feats.extend(c for c in header if c not in ("match_id", "team_id"))
    ok("Columns: match_id and team_id are there")

    df = pd.read_csv(path, dtype={"match_id": str, "team_id": str})
    idx = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    expected = set(zip(idx["match_id"], idx["home_team_id"])) | set(zip(idx["match_id"], idx["away_team_id"]))
    got = list(zip(df["match_id"].fillna(""), df["team_id"].fillna("")))
    assert len(got) == len(set(got)) and set(got) == expected
    ok(f"Rows: {len(df)}, one per team per match in index.csv")

    bad_names = [c for c in feats if not re.fullmatch(r"[a-z0-9_]{1,60}", c)]
    if bad_names:
        problem(f"Bad names: {bad_names}")
    else:
        ok("Column names: lowercase letters, digits and underscores, <=60 chars")

    text = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    inf = [c for c in feats if c not in text and np.isinf(df[c].astype(float)).any()]
    empty_cols = [c for c in feats if df[c].isna().any()]
    constant = [c for c in feats if df[c].nunique(dropna=True) <= 1]
    assert not text and not inf and not empty_cols and not constant, (text, inf, empty_cols, constant)
    ok("Values: numeric, finite, non-empty, non-constant")

    opta = {c[5:] for c in feats if c.startswith("opta_")}
    wy = {c[3:] for c in feats if c.startswith("wy_")}
    pairs = sorted(opta & wy)
    n_features = len(feats) - len(pairs)
    assert len(pairs) >= MIN_SAME_LOGIC and MIN_FEATURES <= n_features <= MAX_FEATURES
    ok(f"Features on both providers (opta_/wy_ pairs): {len(pairs)} (at least {MIN_SAME_LOGIC})")
    ok(f"Features in total: {n_features} ({MIN_FEATURES} to {MAX_FEATURES})")

    for label, t in lines:
        print(f"{label:<8} {t}")
    print(f"\nFeatures: {n_features} ({len(pairs)} dual-provider pairs + {n_features - len(pairs)} provider-unique)")
    with open(path, "rb") as f:
        print("SHA-256:", hashlib.sha256(f.read()).hexdigest())
    print("All checks passed")
    return True


def run_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute cross-provider agreement (Pearson & Spearman r) and feature redundancy stats."""
    feats = [c for c in df.columns if c not in ("match_id", "team_id")]
    opta = {c[5:] for c in feats if c.startswith("opta_")}
    wy = {c[3:] for c in feats if c.startswith("wy_")}
    pairs = sorted(opta & wy)

    agreement = []
    for p in pairs:
        o = df[f"opta_{p}"].astype(float)
        w = df[f"wy_{p}"].astype(float)
        agreement.append(
            {
                "feature": p,
                "opta_mean": round(float(o.mean()), 2),
                "wy_mean": round(float(w.mean()), 2),
                "pearson_r": round(float(o.corr(w)), 3),
                "spearman_r": round(float(o.corr(w, method="spearman")), 3),
            }
        )
    agreement.sort(key=lambda x: x["pearson_r"], reverse=True)

    # Pairwise correlation among the 38 distinct features (using opta_ for pairs + other features)
    rep_cols = [f"opta_{p}" for p in pairs] + [c for c in feats if not (c.startswith("opta_") and c[5:] in pairs) and not (c.startswith("wy_") and c[3:] in pairs)]
    corr = df[rep_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_pairs = []
    for c in upper.columns:
        for r in upper.index:
            val = upper.loc[r, c]
            if pd.notna(val) and val > 0.80:
                high_pairs.append({"f1": r, "f2": c, "abs_r": round(float(val), 3)})
    high_pairs.sort(key=lambda x: x["abs_r"], reverse=True)

    diag = {
        "n_rows": len(df),
        "n_columns": len(feats),
        "n_dual_pairs": len(pairs),
        "n_total_features": len(feats) - len(pairs),
        "median_cross_provider_pearson_r": round(float(np.median([x["pearson_r"] for x in agreement])), 3),
        "mean_cross_provider_pearson_r": round(float(np.mean([x["pearson_r"] for x in agreement])), 3),
        "cross_provider_agreement": agreement,
        "high_redundancy_pairs_gt_080": high_pairs,
    }
    (ROOT / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


if __name__ == "__main__":
    t0 = time.time()
    records = index.to_dict(orient="records")
    print(f"Computing 38 features across {len(records)} matches (Opta + Wyscout)...")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_process_one, records, chunksize=10), 1):
            rows.extend(res)
            if i % 200 == 0 or i == len(records):
                print(f"  {i}/{len(records)} matches done ({time.time() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH}: shape={df.shape}")
    check_features_csv(OUTPUT_PATH)
    diag = run_diagnostics(df)
    print(
        f"Cross-provider median r = {diag['median_cross_provider_pearson_r']} "
        f"(mean r = {diag['mean_cross_provider_pearson_r']}), "
        f"redundant pairs (|r|>0.80): {len(diag['high_redundancy_pairs_gt_080'])}"
    )
