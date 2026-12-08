"""Export Kickbase Scout & 'Why They Won' Post-Match Tactical Autopsy artifacts.

Writes:
  - ``public/data/kickbase_scout.json`` (also ``data/artifacts/kickbase_scout.json``)
  - ``public/data/match_autopsy.json``  (also ``data/artifacts/match_autopsy.json``)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from pipeline.paths import ARTIFACTS, ROOT
from pipeline.team_map import DISPLAY_NAMES

DATASET_DIR = ROOT / "dataset"
PUBLIC_DATA = ROOT / "public" / "data"
PUBLIC_DATA.mkdir(parents=True, exist_ok=True)


def _sf(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def build_kickbase_scout() -> dict[str, Any]:
    """Generate Kickbase projected points, floor/ceiling, captain picks & Root-For guide."""
    xi_path = PUBLIC_DATA / "xi_lab.json"
    xi = json.loads(xi_path.read_text(encoding="utf-8"))
    fixtures = xi.get("fixtures") or []
    teams = xi.get("teams") or {}

    # Map each team to its upcoming match context
    team_ctx: dict[str, dict[str, Any]] = {}
    for fx in fixtures:
        h, a = fx["homeSlug"], fx["awaySlug"]
        b = fx["baseline"]
        team_ctx[h] = {
            "oppSlug": a,
            "oppName": fx["awayName"],
            "isHome": True,
            "winProb": float(b["prob_home"]),
            "drawProb": float(b["prob_draw"]),
            "lossProb": float(b["prob_away"]),
            "oppElo": float(teams.get(a, {}).get("elo", 1500.0)),
            "cardChaos": float(b["highlights"].get("match_card_chaos_index", 10.0)),
            "matchLabel": f"{fx['homeName']} vs {fx['awayName']}",
        }
        team_ctx[a] = {
            "oppSlug": h,
            "oppName": fx["homeName"],
            "isHome": False,
            "winProb": float(b["prob_away"]),
            "drawProb": float(b["prob_draw"]),
            "lossProb": float(b["prob_home"]),
            "oppElo": float(teams.get(h, {}).get("elo", 1500.0)),
            "cardChaos": float(b["highlights"].get("match_card_chaos_index", 10.0)),
            "matchLabel": f"{fx['homeName']} vs {fx['awayName']}",
        }

    players_out: list[dict[str, Any]] = []
    for slug, tdata in teams.items():
        ctx = team_ctx.get(slug)
        if not ctx:
            continue
        tname = tdata["name"]
        win_p = ctx["winProb"]
        draw_p = ctx["drawProb"]
        opp_elo = ctx["oppElo"]
        # Matchup difficulty relative to 1500 Elo
        if win_p >= 0.55:
            diff_label = "Green"
        elif win_p <= 0.28:
            diff_label = "Tough"
        else:
            diff_label = "Neutral"

        for p in tdata.get("squad") or []:
            pos = p["pos"]
            in_xi = bool(p["inLastXI"])
            mins14 = int(p["mins14d"])
            recent_m = int(p["recentMins"])
            g90 = float(p["goalsP90"])
            a90 = float(p["assistsP90"])
            ga90 = float(p["gaP90"])
            yc90 = float(p["yellowP90"])
            ppg = float(p["ppg"])

            # Start probability & rotation safety
            if in_xi and recent_m >= 500:
                start_prob = 0.90 if mins14 < 180 else 0.78
                safety = "Locked" if mins14 < 180 else "Rotation Risk"
            elif in_xi:
                start_prob = 0.78
                safety = "Likely"
            elif recent_m >= 400:
                start_prob = 0.45
                safety = "Bench Impact"
            else:
                start_prob = 0.25
                safety = "Speculative"

            # Faithful Kickbase raw-point projection model
            # Base minutes/raw-action floor by position + team win bonus + G/A upside - card penalty
            pos_raw_base = {"GK": 58.0, "DEF": 62.0, "MID": 68.0, "FWD": 54.0}.get(pos, 60.0)
            win_bonus = 36.0 * win_p + 12.0 * draw_p
            clean_sheet_bonus = (28.0 * win_p) if pos in ("GK", "DEF") else 0.0
            opp_adj = (1520.0 - opp_elo) * 0.06  # easier opponent -> more raw actions
            att_pts = g90 * 95.0 + a90 * 52.0
            ppg_bonus = (ppg - 1.35) * 18.0
            card_pen = yc90 * 16.0
            fatigue_pen = 8.0 if mins14 >= 180 else 0.0

            raw_if_starts = max(
                25.0,
                pos_raw_base + win_bonus + clean_sheet_bonus + opp_adj + att_pts + ppg_bonus - card_pen - fatigue_pen,
            )
            proj = round(raw_if_starts * (0.35 + 0.65 * start_prob), 1)
            floor = round(max(12.0, proj * (0.62 if safety == "Locked" else 0.42) - card_pen * 0.8), 1)
            ceiling = round(raw_if_starts * 1.48 + (45.0 if pos in ("FWD", "MID") else 25.0) * (0.4 + ga90), 1)

            tags: list[str] = []
            if proj >= 125 and safety == "Locked":
                tags.append("Captain Pick")
            if ga90 >= 0.55:
                tags.append("Goal Threat")
            if diff_label == "Green":
                tags.append("Favorable Matchup")
            if mins14 <= 90 and in_xi:
                tags.append("Fresh Legs")
            if mins14 >= 180:
                tags.append("Heavy Workload")
            if yc90 >= 0.32:
                tags.append("Card Magnet")
            if not in_xi and ceiling >= 145:
                tags.append("Differential")

            verdict_parts = [
                f"{int(round(win_p * 100))}% team win prob {'(H)' if ctx['isHome'] else '(A)'} vs {ctx['oppName']}",
            ]
            if ga90 >= 0.40:
                verdict_parts.append(f"{ga90:.2f} G+A/90")
            if mins14 >= 180:
                verdict_parts.append(f"{mins14}m last 14d")
            elif mins14 <= 90 and in_xi:
                verdict_parts.append("fresh legs")

            players_out.append(
                {
                    "id": p["id"],
                    "name": p["name"],
                    "teamSlug": slug,
                    "teamName": tname,
                    "oppName": ctx["oppName"],
                    "isHome": ctx["isHome"],
                    "pos": pos,
                    "inLastXI": in_xi,
                    "safety": safety,
                    "difficulty": diff_label,
                    "kbProjected": proj,
                    "kbFloor": floor,
                    "kbCeiling": ceiling,
                    "teamWinProb": round(win_p, 3),
                    "gaP90": round(ga90, 2),
                    "goalsP90": round(g90, 2),
                    "assistsP90": round(a90, 2),
                    "yellowP90": round(yc90, 2),
                    "mins14d": mins14,
                    "ppg": round(ppg, 2),
                    "tags": tags[:3],
                    "verdict": " · ".join(verdict_parts),
                }
            )

    players_out.sort(key=lambda x: x["kbProjected"], reverse=True)

    # "Who to Root For" Matchday Guide
    root_for: list[dict[str, Any]] = []
    if fixtures:
        # 1. Safest Lock
        safest = max(fixtures, key=lambda fx: max(fx["baseline"]["prob_home"], fx["baseline"]["prob_away"]))
        s_home = safest["baseline"]["prob_home"] >= safest["baseline"]["prob_away"]
        root_for.append(
            {
                "category": "Safest Lock",
                "badge": "BANK",
                "team": safest["homeName"] if s_home else safest["awayName"],
                "match": f"{safest['homeName']} vs {safest['awayName']}",
                "metric": f"{max(safest['baseline']['prob_home'], safest['baseline']['prob_away']) * 100:.0f}% Win Prob",
                "reason": "Highest win probability on the slate — stack defenders & captain picks here for Kickbase win/clean-sheet bonuses.",
            }
        )
        # 2. Must-Watch / Closest Heavyweight Clash
        heavy = max(
            fixtures,
            key=lambda fx: (
                (teams.get(fx["homeSlug"], {}).get("elo", 1500) + teams.get(fx["awaySlug"], {}).get("elo", 1500))
                - 350 * abs(fx["baseline"]["prob_home"] - fx["baseline"]["prob_away"])
            ),
        )
        root_for.append(
            {
                "category": "Match of the Weekend",
                "badge": "MUST-WATCH",
                "team": f"{heavy['homeName']} vs {heavy['awayName']}",
                "match": f"{heavy['homeName']} vs {heavy['awayName']}",
                "metric": f"H {heavy['baseline']['prob_home']*100:.0f}% · D {heavy['baseline']['prob_draw']*100:.0f}% · A {heavy['baseline']['prob_away']*100:.0f}%",
                "reason": "Top combined Elo prestige with a razor-tight probability split — pure Bundesliga drama.",
            }
        )
        # 3. Upset / Underdog Watch (highest live underdog threat where Elo diff is large or away dog >= 28%)
        upset = max(
            fixtures,
            key=lambda fx: min(fx["baseline"]["prob_home"], fx["baseline"]["prob_away"])
            + 0.15 * fx["bestXIAway"]["deltaXpts"],
        )
        u_team = upset["awayName"] if upset["baseline"]["prob_away"] < upset["baseline"]["prob_home"] else upset["homeName"]
        u_prob = min(upset["baseline"]["prob_home"], upset["baseline"]["prob_away"])
        root_for.append(
            {
                "category": "Upset Radar",
                "badge": "UNDERDOG",
                "team": u_team,
                "match": f"{upset['homeName']} vs {upset['awayName']}",
                "metric": f"{u_prob * 100:.0f}% Upset Shot",
                "reason": "Live underdog with strong lineup upside and real punch against the favorite — prime differential hunting ground.",
            }
        )
        # 4. Card Chaos Derby
        chaos = max(fixtures, key=lambda fx: fx["baseline"]["highlights"].get("match_card_chaos_index", 0))
        root_for.append(
            {
                "category": "Card Chaos Alert",
                "badge": "SPICY",
                "team": f"{chaos['homeName']} vs {chaos['awayName']}",
                "match": f"{chaos['homeName']} vs {chaos['awayName']}",
                "metric": f"Chaos Index {chaos['baseline']['highlights']['match_card_chaos_index']:.1f}",
                "reason": "Highest combined squad card-proneness + referee strictness. Watch out for Kickbase yellow/red penalties!",
            }
        )

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "season": xi.get("season"),
        "matchday": xi.get("matchday"),
        "captains": [p for p in players_out if p["safety"] == "Locked"][:5],
        "differentials": sorted(
            [p for p in players_out if p["difficulty"] != "Tough" and p["kbCeiling"] >= 140],
            key=lambda x: x["kbCeiling"],
            reverse=True,
        )[:6],
        "rootFor": root_for,
        "players": players_out,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (ARTIFACTS / "kickbase_scout.json").write_text(text, encoding="utf-8")
    (PUBLIC_DATA / "kickbase_scout.json").write_text(text, encoding="utf-8")
    print(f"[banger_export] Kickbase Scout: {len(players_out)} players, {len(root_for)} root-for picks -> public/data/kickbase_scout.json")
    return payload


def build_match_autopsy() -> dict[str, Any]:
    """Analyze WHY teams won across recent Bundesliga matches + 1,017-match myth-busters."""
    matches = pd.read_parquet(DATASET_DIR / "matches.parquet")
    apps = pd.read_parquet(DATASET_DIR / "appearances.parquet")

    fin = matches[matches["result"].isin(["H", "D", "A"])].copy()
    fin["kickoff"] = pd.to_datetime(fin["kickoff"], errors="coerce")
    fin = fin.sort_values("kickoff").reset_index(drop=True)

    # 1. Season-wide "What Actually Wins Bundesliga Matches?" (across all 1,017 matches!)
    decided = fin[fin["result"].isin(["H", "A"])].copy()

    def _win_rate_when_higher(col_h: str, col_a: str, label: str, invert: bool = False) -> dict[str, Any]:
        sub = decided.dropna(subset=[col_h, col_a])
        if not len(sub):
            return {"metric": label, "winRate": 0.5, "n": 0}
        diff = sub[col_h].astype(float) - sub[col_a].astype(float)
        if invert:
            diff = -diff
        non_tie = sub[diff != 0]
        d_nt = diff[diff != 0]
        won = ((d_nt > 0) & (non_tie["result"] == "H")) | ((d_nt < 0) & (non_tie["result"] == "A"))
        return {
            "metric": label,
            "winRate": round(float(won.mean() * 100), 1),
            "n": int(len(non_tie)),
        }

    myth_busters = [
        _win_rate_when_higher("home_shotsOnTarget", "away_shotsOnTarget", "More Shots on Target"),
        _win_rate_when_higher("home_totalShots", "away_totalShots", "More Total Shots"),
        _win_rate_when_higher("home_passPct", "away_passPct", "Higher Pass Accuracy"),
        _win_rate_when_higher("home_possessionPct", "away_possessionPct", "More Possession"),
        _win_rate_when_higher("home_wonCorners", "away_wonCorners", "More Corners Won"),
        _win_rate_when_higher("home_effectiveTackles", "away_effectiveTackles", "More Tackles Won"),
        _win_rate_when_higher("home_yellowCards", "away_yellowCards", "Fewer Yellow Cards", invert=True),
        _win_rate_when_higher("home_saves", "away_saves", "More GK Saves"),
    ]
    myth_busters.sort(key=lambda x: x["winRate"], reverse=True)

    # 2. Detailed "Why They Won" Autopsy for the last 36 finished Bundesliga matches
    recent = fin.tail(36).iloc[::-1].copy()
    apps_by_ev = {eid: grp for eid, grp in apps.groupby("espn_event_id")}

    autopsies: list[dict[str, Any]] = []
    for _, m in recent.iterrows():
        eid = str(m["espn_event_id"])
        hg, ag = int(m["home_goals"]), int(m["away_goals"])
        res = str(m["result"])
        h_name = m.get("home_name") or DISPLAY_NAMES.get(m["home_slug"], m["home_slug"])
        a_name = m.get("away_name") or DISPLAY_NAMES.get(m["away_slug"], m["away_slug"])

        h_poss, a_poss = _sf(m.get("home_possessionPct"), 50.0), _sf(m.get("away_possessionPct"), 50.0)
        h_pass, a_pass = _sf(m.get("home_passPct"), 80.0), _sf(m.get("away_passPct"), 80.0)
        h_sh, a_sh = _sf(m.get("home_totalShots")), _sf(m.get("away_totalShots"))
        h_sot, a_sot = _sf(m.get("home_shotsOnTarget")), _sf(m.get("away_shotsOnTarget"))
        h_cor, a_cor = _sf(m.get("home_wonCorners")), _sf(m.get("away_wonCorners"))
        h_tkl, a_tkl = _sf(m.get("home_totalTackles")), _sf(m.get("away_totalTackles"))
        h_int, a_int = _sf(m.get("home_interceptions")), _sf(m.get("away_interceptions"))
        h_sav, a_sav = _sf(m.get("home_saves")), _sf(m.get("away_saves"))
        h_fls, a_fls = _sf(m.get("home_foulsCommitted")), _sf(m.get("away_foulsCommitted"))
        h_yc, a_yc = _sf(m.get("home_yellowCards")), _sf(m.get("away_yellowCards"))
        h_rc, a_rc = _sf(m.get("home_redCards")), _sf(m.get("away_redCards"))

        # Classify Win Archetype & top quantitative reasons
        reasons: list[str] = []
        if res == "D":
            winner_name = "Draw"
            if hg + ag >= 4:
                archetype = "Chaotic Goal-Fest Draw"
            elif h_sot + a_sot <= 5:
                archetype = "Tactical Stalemate"
            else:
                archetype = "Shared Spoils"
            if abs(h_sot - a_sot) >= 3:
                better = h_name if h_sot > a_sot else a_name
                reasons.append(f"{better} created more on-target danger ({int(h_sot)}–{int(a_sot)} SoT) but couldn't put it away.")
            if max(h_sav, a_sav) >= 5:
                gk_team = h_name if h_sav >= a_sav else a_name
                reasons.append(f"Goalkeeper rescue: {gk_team} made {int(max(h_sav, a_sav))} saves to protect the point.")
            reasons.append(f"Possession split {h_poss:.0f}%–{a_poss:.0f}% with {int(h_sh)}–{int(a_sh)} total shots.")
        else:
            w_is_h = res == "H"
            winner_name = h_name if w_is_h else a_name
            loser_name = a_name if w_is_h else h_name
            w_g, l_g = (hg, ag) if w_is_h else (ag, hg)
            w_poss, l_poss = (h_poss, a_poss) if w_is_h else (a_poss, h_poss)
            w_sh, l_sh = (h_sh, a_sh) if w_is_h else (a_sh, h_sh)
            w_sot, l_sot = (h_sot, a_sot) if w_is_h else (a_sot, h_sot)
            w_pass, l_pass = (h_pass, a_pass) if w_is_h else (a_pass, h_pass)
            w_sav = h_sav if w_is_h else a_sav
            w_duels, l_duels = (h_tkl + h_int, a_tkl + a_int) if w_is_h else (a_tkl + a_int, h_tkl + h_int)
            l_rc = a_rc if w_is_h else h_rc

            if w_sot < l_sot and w_poss < 48:
                archetype = "Smash & Grab"
            elif w_poss < 46:
                archetype = "Clinical Counter-Punch"
            elif w_poss >= 56 and w_sot >= l_sot + 2:
                archetype = "Total Domination"
            elif w_sav >= 5 and l_g <= 1:
                archetype = "Goalkeeper Masterclass"
            elif w_g + l_g >= 5:
                archetype = "High-Octane Thriller"
            else:
                archetype = "Controlled Execution"

            if w_sot >= l_sot + 2:
                reasons.append(f"Out-created {loser_name} {int(w_sot)}–{int(l_sot)} in shots on target ({int(w_sh)}–{int(l_sh)} total shots).")
            elif w_g >= 2 and w_sot <= 5:
                reasons.append(f"Lethal finishing: scored {w_g} goals from just {int(w_sot)} shots on target ({w_g / max(w_sot, 1) * 100:.0f}% conversion).")
            if w_poss >= 56:
                reasons.append(f"Controlled the ball ({w_poss:.0f}% possession, {w_pass:.0f}% pass accuracy vs {l_pass:.0f}%).")
            elif w_poss <= 45:
                reasons.append(f"Thrived without the ball: won despite only {w_poss:.0f}% possession via direct transitions.")
            if w_sav >= 4 and l_g <= 1:
                reasons.append(f"Brick-wall goalkeeping: {int(w_sav)} saves while allowing only {l_g} goal{'s' if l_g != 1 else ''}.")
            if w_duels >= l_duels + 5:
                reasons.append(f"Won the physical midfield battle ({int(w_duels)} tackles + interceptions vs {int(l_duels)}).")
            if l_rc >= 1:
                reasons.append(f"Disciplinary swing: {loser_name} received a red card.")
            if len(reasons) < 2:
                reasons.append(f"Edged key moments with {w_pass:.0f}% pass accuracy and {int(w_duels)} defensive stops.")

        # Man of the Match from player appearances
        motm = None
        m_apps = apps_by_ev.get(eid)
        if m_apps is not None and len(m_apps):
            played = m_apps[m_apps["played"] == True].copy()  # noqa: E712
            if len(played):
                played["impact"] = (
                    played["goals"].fillna(0) * 4.0
                    + played["assists"].fillna(0) * 2.5
                    + played["shots_on_target"].fillna(0) * 0.8
                    + played["saves"].fillna(0) * 0.9
                    - played["yellow_cards"].fillna(0) * 0.6
                    - played["red_cards"].fillna(0) * 3.0
                )
                top = played.sort_values("impact", ascending=False).iloc[0]
                motm = {
                    "name": str(top["player_name"]),
                    "team": DISPLAY_NAMES.get(str(top["team_slug"]), str(top["team_slug"])),
                    "pos": str(top["position_group"]),
                    "goals": int(top.get("goals") or 0),
                    "assists": int(top.get("assists") or 0),
                    "sot": int(top.get("shots_on_target") or 0),
                    "saves": int(top.get("saves") or 0),
                    "minutes": int(top.get("minutes_played") or 0),
                }

        # 6-axis normalized radar (0..100 scale for clean Recharts RadarChart)
        radar = [
            {"axis": "Possession", "home": round(h_poss, 1), "away": round(a_poss, 1)},
            {"axis": "Pass Acc", "home": round(h_pass, 1), "away": round(a_pass, 1)},
            {"axis": "On Target", "home": round(min(100.0, h_sot * 10.0), 1), "away": round(min(100.0, a_sot * 10.0), 1)},
            {"axis": "Shot Vol", "home": round(min(100.0, h_sh * 4.5), 1), "away": round(min(100.0, a_sh * 4.5), 1)},
            {"axis": "Press/Duels", "home": round(min(100.0, (h_tkl + h_int) * 2.8), 1), "away": round(min(100.0, (a_tkl + a_int) * 2.8), 1)},
            {"axis": "Pressure", "home": round(min(100.0, h_cor * 9.0), 1), "away": round(min(100.0, a_cor * 9.0), 1)},
        ]

        autopsies.append(
            {
                "matchId": eid,
                "season": int(m["season_year"]),
                "matchday": int(m["matchday"]) if pd.notna(m.get("matchday")) else None,
                "kickoff": pd.Timestamp(m["kickoff"]).strftime("%Y-%m-%d"),
                "homeSlug": str(m["home_slug"]),
                "awaySlug": str(m["away_slug"]),
                "homeName": str(h_name),
                "awayName": str(a_name),
                "homeGoals": hg,
                "awayGoals": ag,
                "result": res,
                "winner": winner_name,
                "archetype": archetype,
                "reasons": reasons[:3],
                "motm": motm,
                "referee": m.get("referee") if pd.notna(m.get("referee")) else None,
                "formations": f"{m.get('home_formation') or '—'} vs {m.get('away_formation') or '—'}",
                "stats": [
                    {"label": "Possession %", "home": round(h_poss, 1), "away": round(a_poss, 1)},
                    {"label": "Pass Accuracy %", "home": round(h_pass, 1), "away": round(a_pass, 1)},
                    {"label": "Total Shots", "home": int(h_sh), "away": int(a_sh)},
                    {"label": "Shots on Target", "home": int(h_sot), "away": int(a_sot)},
                    {"label": "Corners", "home": int(h_cor), "away": int(a_cor)},
                    {"label": "Tackles + Interceptions", "home": int(h_tkl + h_int), "away": int(a_tkl + a_int)},
                    {"label": "GK Saves", "home": int(h_sav), "away": int(a_sav)},
                    {"label": "Fouls", "home": int(h_fls), "away": int(a_fls)},
                    {"label": "Yellow Cards", "home": int(h_yc), "away": int(a_yc)},
                ],
                "radar": radar,
            }
        )

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "nMatchesAnalyzed": int(len(fin)),
        "mythBusters": myth_busters,
        "recentMatches": autopsies,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (ARTIFACTS / "match_autopsy.json").write_text(text, encoding="utf-8")
    (PUBLIC_DATA / "match_autopsy.json").write_text(text, encoding="utf-8")
    print(f"[banger_export] Match Autopsy: {len(autopsies)} recent matches + {len(myth_busters)} myth-busters -> public/data/match_autopsy.json")
    return payload


if __name__ == "__main__":
    build_kickbase_scout()
    build_match_autopsy()
