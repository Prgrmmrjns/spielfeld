"""Export interactive XI Lab & Model Zoo JSON artifacts for Next.js and Firestore.

Writes:
  - ``public/data/xi_lab.json``    (also ``data/artifacts/xi_lab.json``)
  - ``public/data/model_zoo.json`` (also ``data/artifacts/model_zoo.json``)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.ingest.openliga import matches_frame
from pipeline.model.lineup_whatif import LineupWhatIfEngine
from pipeline.paths import ARTIFACTS, CURRENT_OPENLIGA_SEASON, ROOT
from pipeline.team_map import DISPLAY_NAMES

PUBLIC_DATA = ROOT / "public" / "data"
PUBLIC_DATA.mkdir(parents=True, exist_ok=True)


def export_xi_lab() -> dict[str, Any]:
    eng = LineupWhatIfEngine.load()
    st = eng.state
    latest_ts = max(st.last_played.values()) if st.last_played else pd.Timestamp.now()
    cut14 = latest_ts - pd.Timedelta(days=14)

    # Upcoming matchday fixtures from OpenLigaDB
    ol = matches_frame(years=[CURRENT_OPENLIGA_SEASON])
    upcoming = ol[~ol["finished"]].sort_values("kickoff")
    if len(upcoming):
        next_md = int(upcoming["matchday"].iloc[0])
        slate = upcoming[upcoming["matchday"] == next_md].copy()
    else:
        next_md = int(ol["matchday"].max())
        slate = ol[ol["matchday"] == next_md].copy()

    # Build team profiles & active squad pools for all 18 teams in current season
    active_slugs = sorted(set(ol["home_slug"].dropna()) | set(ol["away_slug"].dropna()))
    teams_out: dict[str, Any] = {}

    for slug in active_slugs:
        pool = eng.squad_pool(slug, lookback_days=240, top_k=22)
        def_xi = eng.default_xi(slug)
        players_enriched = []
        for p in pool:
            pid = p["player_id"]
            hist = st.player_hist.get(pid, [])
            recent = hist[-10:]
            rm = sum(h["mins"] for h in recent)
            denom = (rm + 270.0) / 90.0
            g90 = (sum(h["goals"] for h in recent) + 0.12 * 3.0) / denom
            a90 = (sum(h["assists"] for h in recent) + 0.08 * 3.0) / denom
            yc90 = (sum(h["yc"] for h in recent) + 0.18 * 3.0) / denom
            m14 = sum(h["mins"] for h in hist if h["kickoff"] >= cut14)
            career_m = sum(h["mins"] for h in hist)
            n_g = len(hist)
            ppg = (sum(h["team_pts"] for h in hist) + 5.0 * 1.35) / (n_g + 5.0)
            players_enriched.append(
                {
                    "id": pid,
                    "name": p["player_name"],
                    "pos": p["position_group"],
                    "inLastXI": pid in def_xi,
                    "recentMins": int(p["recent_mins"]),
                    "careerMins": int(career_m),
                    "mins14d": int(m14),
                    "goalsP90": round(g90, 3),
                    "assistsP90": round(a90, 3),
                    "gaP90": round(g90 + a90, 3),
                    "yellowP90": round(yc90, 3),
                    "ppg": round(ppg, 2),
                }
            )

        # Top teammate chemistry duos inside this squad
        pids = [p["id"] for p in players_enriched]
        duos = []
        for p1, p2 in combinations(sorted(pids), 2):
            ds = st.duo_stats.get((p1, p2))
            if ds and ds[0] >= 3:
                g, _m, pts, gd = ds
                duos.append(
                    {
                        "p1": p1,
                        "p2": p2,
                        "p1Name": st.player_names.get(p1, p1),
                        "p2Name": st.player_names.get(p2, p2),
                        "games": int(g),
                        "ppg": round((pts + 4.0 * 1.35) / (g + 4.0), 2),
                        "gd": round(gd / (g + 4.0), 2),
                    }
                )
        duos.sort(key=lambda x: (x["ppg"], x["games"]), reverse=True)

        coach_id, coach_name = st.team_last_coach.get(slug, (None, None))
        teams_out[slug] = {
            "slug": slug,
            "name": DISPLAY_NAMES.get(slug, slug),
            "elo": round(st.elo.get(slug, 1500.0), 1),
            "coach": coach_name,
            "formation": st.formation_hist[slug][-1] if st.formation_hist[slug] else "4-2-3-1",
            "defaultXI": def_xi,
            "squad": players_enriched,
            "topDuos": duos[:15],
        }

    # Build upcoming fixtures with Best-XI optimization & PvP nemesis highlights
    fixtures_out = []
    for _, m in slate.iterrows():
        h, a = m["home_slug"], m["away_slug"]
        if h not in teams_out or a not in teams_out:
            continue
        base = eng.predict_match(h, a)
        opt_h = eng.find_best_xi(h, a, optimize_side="home", max_rounds=1)
        opt_a = eng.find_best_xi(h, a, optimize_side="away", max_rounds=1)

        # Single-player swap marginal impact for each bench player vs weakest starter
        def _bench_impacts(side: str) -> list[dict[str, Any]]:
            tslug = h if side == "home" else a
            base_h_xi = list(teams_out[h]["defaultXI"])
            base_a_xi = list(teams_out[a]["defaultXI"])
            cur_xi = base_h_xi if side == "home" else base_a_xi
            score_k = "xpts_home" if side == "home" else "xpts_away"
            base_s = base[score_k]
            impacts = []
            squad = teams_out[tslug]["squad"]
            bench = [p for p in squad if p["id"] not in cur_xi and p["pos"] != "GK"][:8]
            outfield_starters = [pid for pid in cur_xi if st.player_positions.get(pid, "MID") != "GK"]
            if not outfield_starters:
                return []
            # Evaluate swapping each bench player in for the starter with lowest recent G+A/90
            target_out = outfield_starters[-1]
            for bp in bench:
                cand = [bp["id"] if x == target_out else x for x in cur_xi]
                pr = eng.predict_match(
                    h, a,
                    cand if side == "home" else base_h_xi,
                    base_a_xi if side == "home" else cand,
                )
                impacts.append(
                    {
                        "playerIn": bp["id"],
                        "playerInName": bp["name"],
                        "replaces": target_out,
                        "replacesName": st.player_names.get(target_out, target_out),
                        "deltaXpts": round(pr[score_k] - base_s, 4),
                        "newProbHome": pr["prob_home"],
                        "newProbDraw": pr["prob_draw"],
                        "newProbAway": pr["prob_away"],
                    }
                )
            impacts.sort(key=lambda x: x["deltaXpts"], reverse=True)
            return impacts

        # Top PvP Nemesis duels between the two squads
        h_ids = [p["id"] for p in teams_out[h]["squad"][:15]]
        a_ids = [p["id"] for p in teams_out[a]["squad"][:15]]
        pvp_duels = []
        for hp in h_ids:
            for ap in a_ids:
                ps = st.pvp_stats.get((hp, ap))
                if ps and ps[0] >= 2:
                    g, w, d, gd = ps
                    wr = (w + 0.5 * d) / g
                    pvp_duels.append(
                        {
                            "homePlayer": st.player_names.get(hp, hp),
                            "awayPlayer": st.player_names.get(ap, ap),
                            "games": int(g),
                            "homeWinRate": round(wr, 2),
                            "homeGdAvg": round(gd / g, 2),
                        }
                    )
        pvp_duels.sort(key=lambda x: (abs(x["homeGdAvg"]), x["games"]), reverse=True)

        fixtures_out.append(
            {
                "matchId": str(m["ol_match_id"]),
                "matchday": int(m["matchday"]),
                "kickoff": pd.Timestamp(m["kickoff"]).isoformat(),
                "homeSlug": h,
                "awaySlug": a,
                "homeName": DISPLAY_NAMES.get(h, h),
                "awayName": DISPLAY_NAMES.get(a, a),
                "homeIcon": m.get("home_icon"),
                "awayIcon": m.get("away_icon"),
                "baseline": base,
                "bestXIHome": {
                    "optimizedXI": opt_h["optimized_xi"],
                    "deltaXpts": opt_h["delta_xpts"],
                    "swaps": opt_h["swaps"],
                    "pred": opt_h["optimized_pred"],
                },
                "bestXIAway": {
                    "optimizedXI": opt_a["optimized_xi"],
                    "deltaXpts": opt_a["delta_xpts"],
                    "swaps": opt_a["swaps"],
                    "pred": opt_a["optimized_pred"],
                },
                "benchImpactsHome": _bench_impacts("home"),
                "benchImpactsAway": _bench_impacts("away"),
                "pvpDuels": pvp_duels[:10],
            }
        )

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "season": f"{CURRENT_OPENLIGA_SEASON}/{str(CURRENT_OPENLIGA_SEASON + 1)[2:]}",
        "matchday": next_md,
        "fixtures": fixtures_out,
        "teams": teams_out,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (ARTIFACTS / "xi_lab.json").write_text(text, encoding="utf-8")
    (PUBLIC_DATA / "xi_lab.json").write_text(text, encoding="utf-8")

    # Also export Model Zoo comparison JSON
    pro_path = ARTIFACTS / "pro_ensemble_report.json"
    if pro_path.exists():
        pro = json.loads(pro_path.read_text(encoding="utf-8"))
        zoo = {
            "generatedAt": payload["generatedAt"],
            "nTotalMatches": pro["n_total_matches"],
            "nBundesligaOOF": pro["n_bundesliga_oof"],
            "leagues": pro["leagues"],
            "models": pro["overall_bundesliga_oof"],
            "perSeason": pro["per_season"],
        }
        ztxt = json.dumps(zoo, indent=2, ensure_ascii=False)
        (ARTIFACTS / "model_zoo.json").write_text(ztxt, encoding="utf-8")
        (PUBLIC_DATA / "model_zoo.json").write_text(ztxt, encoding="utf-8")

    print(f"[xi_lab_export] Exported MD{next_md}: {len(fixtures_out)} fixtures, {len(teams_out)} teams -> public/data/xi_lab.json")
    return payload


if __name__ == "__main__":
    export_xi_lab()
