"""Tests for rich Bundesliga features: strict no-leakage, chemistry, PvP duels, coaches."""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline.features.rich_features import (
    BundesligaState,
    all_rich_feature_columns,
    build_rich_feature_matrix,
)
from pipeline.ingest.espn import _parse_minute, position_group


def _synthetic_dataset():
    """Create a 3-match synthetic Bundesliga dataset to test state evolution."""
    matches = pd.DataFrame(
        [
            {
                "match_uid": "2024_bayern_dortmund_20240824",
                "espn_event_id": "1001",
                "season_year": 2024,
                "matchday": 1,
                "kickoff": pd.Timestamp("2024-08-24 15:30:00"),
                "home_slug": "bayern",
                "away_slug": "dortmund",
                "home_name": "Bayern München",
                "away_name": "Borussia Dortmund",
                "home_goals": 3,
                "away_goals": 1,
                "result": "H",
                "home_coach_id": "pe1",
                "home_coach": "Vincent Kompany",
                "away_coach_id": "pe2",
                "away_coach": "Nuri Sahin",
                "home_formation": "4-2-3-1",
                "away_formation": "4-2-3-1",
                "referee": "Felix Zwayer",
                "home_possessionPct": 62.0,
                "away_possessionPct": 38.0,
                "home_yellowCards": 2.0,
                "away_yellowCards": 3.0,
                "home_redCards": 0.0,
                "away_redCards": 0.0,
                "AvgH": 1.65,
                "AvgD": 4.20,
                "AvgA": 4.80,
            },
            {
                "match_uid": "2024_bayern_leipzig_20240831",
                "espn_event_id": "1002",
                "season_year": 2024,
                "matchday": 2,
                "kickoff": pd.Timestamp("2024-08-31 15:30:00"),
                "home_slug": "bayern",
                "away_slug": "leipzig",
                "home_name": "Bayern München",
                "away_name": "RB Leipzig",
                "home_goals": 2,
                "away_goals": 0,
                "result": "H",
                "home_coach_id": "pe1",
                "home_coach": "Vincent Kompany",
                "away_coach_id": "pe3",
                "away_coach": "Marco Rose",
                "home_formation": "4-2-3-1",
                "away_formation": "4-4-2",
                "referee": "Felix Zwayer",
                "home_possessionPct": 58.0,
                "away_possessionPct": 42.0,
                "home_yellowCards": 1.0,
                "away_yellowCards": 2.0,
                "home_redCards": 0.0,
                "away_redCards": 0.0,
                "AvgH": 1.55,
                "AvgD": 4.50,
                "AvgA": 5.50,
            },
            {
                "match_uid": "2024_dortmund_bayern_20240914",
                "espn_event_id": "1003",
                "season_year": 2024,
                "matchday": 3,
                "kickoff": pd.Timestamp("2024-09-14 18:30:00"),
                "home_slug": "dortmund",
                "away_slug": "bayern",
                "home_name": "Borussia Dortmund",
                "away_name": "Bayern München",
                "home_goals": 0,
                "away_goals": 2,
                "result": "A",
                "home_coach_id": "pe2",
                "home_coach": "Nuri Sahin",
                "away_coach_id": "pe1",
                "away_coach": "Vincent Kompany",
                "home_formation": "4-2-3-1",
                "away_formation": "4-2-3-1",
                "referee": "Felix Zwayer",
                "home_possessionPct": 45.0,
                "away_possessionPct": 55.0,
                "home_yellowCards": 2.0,
                "away_yellowCards": 1.0,
                "home_redCards": 0.0,
                "away_redCards": 0.0,
                "AvgH": 3.40,
                "AvgD": 3.80,
                "AvgA": 2.00,
            },
        ]
    )

    apps = []
    # Match 1001: bayern (p1, p2) vs dortmund (p3, p4)
    for eid, h, a, h_players, a_players in [
        ("1001", "bayern", "dortmund", [("p1", "FWD", 2), ("p2", "MID", 1)], [("p3", "DEF", 0), ("p4", "GK", 0)]),
        ("1002", "bayern", "leipzig", [("p1", "FWD", 1), ("p2", "MID", 1)], [("p5", "DEF", 0), ("p6", "GK", 0)]),
        ("1003", "dortmund", "bayern", [("p3", "DEF", 0), ("p4", "GK", 0)], [("p1", "FWD", 2), ("p2", "MID", 0)]),
    ]:
        for side, team, plist in [("home", h, h_players), ("away", a, a_players)]:
            for pid, pg, goals in plist:
                apps.append(
                    {
                        "espn_event_id": eid,
                        "side": side,
                        "team_slug": team,
                        "player_id": pid,
                        "player_name": f"Player_{pid}",
                        "position_group": pg,
                        "starter": True,
                        "played": True,
                        "minutes_played": 90,
                        "goals": float(goals),
                        "assists": 0.0,
                        "shots": float(goals + 1),
                        "shots_on_target": float(goals),
                        "yellow_cards": 1.0 if pid == "p3" else 0.0,
                        "red_cards": 0.0,
                        "saves": 3.0 if pg == "GK" else 0.0,
                        "goals_conceded": 2.0 if pg == "GK" else 0.0,
                    }
                )
    return matches, pd.DataFrame(apps)


def test_parse_minute_and_positions():
    assert _parse_minute("73'") == 73
    assert _parse_minute("45'+2'") == 47
    assert _parse_minute(None) is None
    assert position_group("GK") == "GK"
    assert position_group("CD-L") == "DEF"
    assert position_group("CDM") == "MID"
    assert position_group("ST") == "FWD"


def test_no_leakage_and_synergy_pvp_evolution():
    matches, apps = _synthetic_dataset()
    df, state = build_rich_feature_matrix(matches, apps, save=False)

    # Match 1: completely pre-match (zero prior history!)
    m0 = df.iloc[0]
    assert m0["elo_home"] == 1500.0
    assert m0["xi_chem_shared_games_home"] == 0.0
    assert m0["xi_pvp_known_pairs"] == 0.0
    assert m0["coach_tenure_home"] == 0.0
    assert m0["coach_new_bounce_home"] == 1.0

    # Match 2: p1 & p2 played 1 match together (won 3-1), coach tenure = 1
    m1 = df.iloc[1]
    assert m1["xi_chem_shared_games_home"] == 1.0
    assert m1["xi_chem_familiarity_home"] == 1.0
    assert m1["xi_chem_ppg_home"] > 1.35  # won together!
    assert m1["coach_tenure_home"] == 1.0
    assert m1["ref_games"] == 1.0

    # Match 3: Dortmund (p3, p4) at home vs Bayern (p1, p2) away -> PvP pairs MUST be known!
    m2 = df.iloc[2]
    assert m2["xi_pvp_known_pairs"] == 4.0  # 2x2 opposing pairs met in Match 1
    assert m2["xi_pvp_win_rate_home"] < 0.5  # Dortmund lost Match 1 to Bayern
    assert m2["xi_pvp_gd_edge_home"] < 0.0
    assert m2["coach_h2h_games"] == 1.0
    assert m2["coach_h2h_home_wr"] < 0.5

    # Strict no-leakage check: mutating Match 3's result must NOT change Match 1 or Match 2 features!
    matches_alt = matches.copy()
    matches_alt.loc[2, "home_goals"] = 5
    matches_alt.loc[2, "away_goals"] = 0
    matches_alt.loc[2, "result"] = "H"
    df_alt, _ = build_rich_feature_matrix(matches_alt, apps, save=False)

    fcols = all_rich_feature_columns(include_odds=True)
    pd.testing.assert_frame_equal(
        df.iloc[:2][fcols].reset_index(drop=True),
        df_alt.iloc[:2][fcols].reset_index(drop=True),
    )
