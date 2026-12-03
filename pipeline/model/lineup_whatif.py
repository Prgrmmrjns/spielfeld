"""Walk-forward LightGBM model + True Lineup What-If & Best-XI Simulator.

Uses the 140+ pre-match features from ``pipeline.features.rich_features``
(including player form, fatigue, teammate chemistry, PvP nemesis duels,
coaches, formations, and referee card profiles) to:
  1. Run season-based walk-forward validation + feature-group ablation.
  2. Train a full LightGBM model on all finished matches (pure football features
     so lineup/player/coach signals drive the counterfactuals).
  3. Power ``LineupWhatIfEngine``:
       - Predict H/D/A probabilities for any hypothetical XI vs opponent XI.
       - Compute exact what-if deltas for swapping Player A -> Player B.
       - Run coordinate-ascent optimization to find the **Best Starting XI**
         for a team's next match!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from pipeline.features.rich_features import (
    RICH_FEATURE_GROUPS,
    BundesligaState,
    all_rich_feature_columns,
    build_rich_feature_matrix,
)
from pipeline.paths import ARTIFACTS, MODELS
from pipeline.team_map import DISPLAY_NAMES

MODEL_PATH = MODELS / "rich_lgbm.joblib"
STATE_PATH = MODELS / "bundesliga_state.joblib"
REPORT_PATH = ARTIFACTS / "rich_model_report.json"

LGB_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 3.0,
    "n_estimators": 250,
    "random_state": 42,
    "verbose": -1,
}


def _brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(3)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _fit_lgb(X_train: pd.DataFrame, y_train: np.ndarray) -> lgb.LGBMClassifier:
    clf = lgb.LGBMClassifier(**LGB_PARAMS)
    clf.fit(X_train, y_train)
    return clf


def walk_forward_eval(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Expanding-window walk-forward validation by season_year."""
    fin = df[df["y"].notna()].copy().reset_index(drop=True)
    seasons = sorted(fin["season_year"].unique())
    if len(seasons) < 2:
        raise ValueError(f"Need >= 2 seasons for walk-forward eval, got {seasons}")

    oof_probs = np.full((len(fin), 3), np.nan)
    per_season: dict[str, dict[str, float]] = {}

    for i in range(1, len(seasons)):
        test_s = seasons[i]
        tr = fin["season_year"] < test_s
        te = fin["season_year"] == test_s
        if tr.sum() < 100 or te.sum() < 10:
            continue
        clf = _fit_lgb(fin.loc[tr, feature_cols], fin.loc[tr, "y"].astype(int).values)
        probs = clf.predict_proba(fin.loc[te, feature_cols])
        oof_probs[te.values] = probs
        y_te = fin.loc[te, "y"].astype(int).values
        per_season[str(test_s)] = {
            "n": int(te.sum()),
            "log_loss": round(float(log_loss(y_te, probs, labels=[0, 1, 2])), 4),
            "brier": round(_brier_multiclass(y_te, probs), 4),
            "accuracy": round(float(accuracy_score(y_te, probs.argmax(axis=1))), 4),
        }

    valid = ~np.isnan(oof_probs[:, 0])
    y_v = fin.loc[valid, "y"].astype(int).values
    p_v = oof_probs[valid]

    res: dict[str, Any] = {
        "n_oof": int(valid.sum()),
        "log_loss": round(float(log_loss(y_v, p_v, labels=[0, 1, 2])), 4),
        "brier": round(_brier_multiclass(y_v, p_v), 4),
        "accuracy": round(float(accuracy_score(y_v, p_v.argmax(axis=1))), 4),
        "per_season": per_season,
    }

    # Compare vs bookmaker implied probabilities where available
    has_odds = valid & fin["imp_home"].notna().values & fin["imp_draw"].notna().values & fin["imp_away"].notna().values
    if has_odds.sum() > 20:
        y_o = fin.loc[has_odds, "y"].astype(int).values
        p_m = fin.loc[has_odds, ["imp_home", "imp_draw", "imp_away"]].values
        p_l = oof_probs[has_odds]
        res["bookmaker_log_loss"] = round(float(log_loss(y_o, p_m, labels=[0, 1, 2])), 4)
        res["bookmaker_accuracy"] = round(float(accuracy_score(y_o, p_m.argmax(axis=1))), 4)
        # Grid search simple convex blend alpha * market + (1-alpha) * model
        best_a, best_ll = 0.8, 99.0
        for a in np.linspace(0.0, 1.0, 21):
            ll = float(log_loss(y_o, a * p_m + (1.0 - a) * p_l, labels=[0, 1, 2]))
            if ll < best_ll:
                best_ll, best_a = ll, float(a)
        res["blend_alpha_market"] = round(best_a, 2)
        res["blend_log_loss"] = round(best_ll, 4)

    return res


def run_ablation(df: pd.DataFrame) -> dict[str, Any]:
    """Leave-one-group-out ablation across all 7 non-odds feature groups."""
    full_cols = all_rich_feature_columns(include_odds=False)
    base = walk_forward_eval(df, full_cols)
    base_ll = base["log_loss"]

    group_results = []
    for gname, gcols in RICH_FEATURE_GROUPS.items():
        if gname == "odds":
            continue
        reduced = [c for c in full_cols if c not in gcols]
        ev = walk_forward_eval(df, reduced)
        delta_ll = round(ev["log_loss"] - base_ll, 5)
        group_results.append(
            {
                "group": gname,
                "n_features": len(gcols),
                "log_loss_without": ev["log_loss"],
                "delta_log_loss": delta_ll,
                "helps": delta_ll > 0,
            }
        )
    group_results.sort(key=lambda x: x["delta_log_loss"], reverse=True)
    return {"full_model": base, "leave_one_group_out": group_results}


def train_and_save() -> tuple[lgb.LGBMClassifier, BundesligaState, dict[str, Any]]:
    """Build rich features, run walk-forward + ablation, train full model, save artifacts."""
    df, state = build_rich_feature_matrix(save=True)
    feature_cols = all_rich_feature_columns(include_odds=False)

    print(f"[model] Running walk-forward & ablation on {len(df)} matches, {len(feature_cols)} features...")
    ablation = run_ablation(df)

    fin = df[df["y"].notna()].copy()
    clf = _fit_lgb(fin[feature_cols], fin["y"].astype(int).values)

    importances = sorted(
        zip(feature_cols, clf.feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )

    joblib.dump({"model": clf, "feature_cols": feature_cols}, MODEL_PATH)
    joblib.dump(state, STATE_PATH)

    report = {
        "n_matches_total": int(len(df)),
        "n_matches_finished": int(len(fin)),
        "n_features": len(feature_cols),
        "n_players_tracked": len(state.player_hist),
        "n_teammate_pairs": len(state.duo_stats),
        "n_pvp_pairs": len(state.pvp_stats),
        "ablation": ablation,
        "top_25_features": [{"feature": f, "importance": int(imp)} for f, imp in importances[:25]],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[model] Saved model ->", MODEL_PATH)
    print("[model] Full OOF:", json.dumps(ablation["full_model"], indent=2))
    print("[model] Top 10 features:", [x["feature"] for x in report["top_25_features"][:10]])
    return clf, state, report


class LineupWhatIfEngine:
    """Counterfactual What-If Lineup & Best-XI Simulator."""

    def __init__(self, model: lgb.LGBMClassifier, feature_cols: list[str], state: BundesligaState) -> None:
        self.model = model
        self.feature_cols = feature_cols
        self.state = state

    @classmethod
    def load(cls) -> "LineupWhatIfEngine":
        bundle = joblib.load(MODEL_PATH)
        state = joblib.load(STATE_PATH)
        return cls(bundle["model"], bundle["feature_cols"], state)

    def squad_pool(self, team_slug: str, lookback_days: int = 180, top_k: int = 22) -> list[dict[str, Any]]:
        """Return active squad players for a team sorted by recent minutes."""
        latest_ts = max(self.state.last_played.values()) if self.state.last_played else pd.Timestamp.now()
        cutoff = latest_ts - pd.Timedelta(days=lookback_days)
        pool = []
        for pid, hist in self.state.player_hist.items():
            if self.state.player_last_team.get(pid) != team_slug:
                continue
            recent_mins = sum(h["mins"] for h in hist if h["kickoff"] >= cutoff and h["team"] == team_slug)
            if recent_mins <= 0:
                continue
            pool.append(
                {
                    "player_id": pid,
                    "player_name": self.state.player_names.get(pid, pid),
                    "position_group": self.state.player_positions.get(pid, "MID"),
                    "recent_mins": recent_mins,
                    "in_last_xi": pid in self.state.last_xi.get(team_slug, set()),
                }
            )
        pool.sort(key=lambda x: (x["in_last_xi"], x["recent_mins"]), reverse=True)
        return pool[:top_k]

    def default_xi(self, team_slug: str) -> list[str]:
        last = list(self.state.last_xi.get(team_slug, set()))
        if len(last) == 11:
            return last
        pool = self.squad_pool(team_slug, top_k=15)
        gks = [p["player_id"] for p in pool if p["position_group"] == "GK"]
        outfield = [p["player_id"] for p in pool if p["position_group"] != "GK"]
        xi = (gks[:1] + outfield[:10])[:11]
        return xi

    def predict_match(
        self,
        home_slug: str,
        away_slug: str,
        home_xi: list[str] | None = None,
        away_xi: list[str] | None = None,
        kickoff: pd.Timestamp | None = None,
        season_year: int = 2026,
        home_coach_id: str | None = None,
        away_coach_id: str | None = None,
        home_formation: str | None = None,
        away_formation: str | None = None,
        referee: str | None = None,
    ) -> dict[str, Any]:
        h_xi = home_xi or self.default_xi(home_slug)
        a_xi = away_xi or self.default_xi(away_slug)
        ko = kickoff or (max(self.state.last_played.values()) + pd.Timedelta(days=7))
        hc = home_coach_id or (self.state.team_last_coach.get(home_slug) or (None, None))[0]
        ac = away_coach_id or (self.state.team_last_coach.get(away_slug) or (None, None))[0]
        hf = home_formation or (self.state.formation_hist[home_slug][-1] if self.state.formation_hist[home_slug] else None)
        af = away_formation or (self.state.formation_hist[away_slug][-1] if self.state.formation_hist[away_slug] else None)

        feats = self.state.extract_match_features(
            home_slug=home_slug,
            away_slug=away_slug,
            kickoff=ko,
            season_year=season_year,
            home_xi=h_xi,
            away_xi=a_xi,
            home_coach_id=hc,
            away_coach_id=ac,
            home_formation=hf,
            away_formation=af,
            referee=referee,
        )
        X = pd.DataFrame([feats])[self.feature_cols]
        probs = self.model.predict_proba(X)[0]
        ph, pd_, pa = float(probs[0]), float(probs[1]), float(probs[2])
        return {
            "home_slug": home_slug,
            "away_slug": away_slug,
            "prob_home": round(ph, 4),
            "prob_draw": round(pd_, 4),
            "prob_away": round(pa, 4),
            "xpts_home": round(3.0 * ph + 1.0 * pd_, 4),
            "xpts_away": round(3.0 * pa + 1.0 * pd_, 4),
            "highlights": {
                "elo_diff": round(feats["elo_diff"], 1),
                "xi_ga_p90_diff": round(feats["xi_ga_p90_diff"], 3),
                "xi_chem_ppg_home": round(feats["xi_chem_ppg_home"], 3),
                "xi_chem_ppg_away": round(feats["xi_chem_ppg_away"], 3),
                "xi_pvp_win_rate_home": round(feats["xi_pvp_win_rate_home"], 3),
                "xi_pvp_known_pairs": int(feats["xi_pvp_known_pairs"]),
                "xi_mins_14d_home": int(feats["xi_mins_14d_home"]),
                "xi_mins_14d_away": int(feats["xi_mins_14d_away"]),
                "match_card_chaos_index": round(feats["match_card_chaos_index"], 2),
            },
        }

    def find_best_xi(
        self,
        home_slug: str,
        away_slug: str,
        optimize_side: str = "home",
        max_rounds: int = 2,
    ) -> dict[str, Any]:
        """Coordinate-ascent search over a team's active squad pool to maximize expected points."""
        target_team = home_slug if optimize_side == "home" else away_slug
        pool = self.squad_pool(target_team, top_k=22)
        base_h = self.default_xi(home_slug)
        base_a = self.default_xi(away_slug)
        base_pred = self.predict_match(home_slug, away_slug, base_h, base_a)

        best_xi = list(base_h if optimize_side == "home" else base_a)
        score_key = "xpts_home" if optimize_side == "home" else "xpts_away"
        best_score = base_pred[score_key]

        pos_map = {p["player_id"]: p["position_group"] for p in pool}
        pool_ids = [p["player_id"] for p in pool]

        swaps_made: list[dict[str, Any]] = []
        for _ in range(max_rounds):
            improved = False
            for idx in range(len(best_xi)):
                p_out = best_xi[idx]
                p_out_pos = pos_map.get(p_out, self.state.player_positions.get(p_out, "MID"))
                best_cand = None
                best_cand_score = best_score

                for p_in in pool_ids:
                    if p_in in best_xi:
                        continue
                    p_in_pos = pos_map.get(p_in, "MID")
                    # Keep GK <-> GK and outfield <-> outfield
                    if (p_out_pos == "GK") != (p_in_pos == "GK"):
                        continue
                    cand_xi = list(best_xi)
                    cand_xi[idx] = p_in
                    pred = self.predict_match(
                        home_slug,
                        away_slug,
                        cand_xi if optimize_side == "home" else base_h,
                        base_a if optimize_side == "home" else cand_xi,
                    )
                    if pred[score_key] > best_cand_score + 1e-4:
                        best_cand_score = pred[score_key]
                        best_cand = p_in

                if best_cand is not None:
                    swaps_made.append(
                        {
                            "out": self.state.player_names.get(p_out, p_out),
                            "in": self.state.player_names.get(best_cand, best_cand),
                            "delta_xpts": round(best_cand_score - best_score, 4),
                        }
                    )
                    best_xi[idx] = best_cand
                    best_score = best_cand_score
                    improved = True
            if not improved:
                break

        opt_pred = self.predict_match(
            home_slug,
            away_slug,
            best_xi if optimize_side == "home" else base_h,
            base_a if optimize_side == "home" else best_xi,
        )
        return {
            "target_team": DISPLAY_NAMES.get(target_team, target_team),
            "side": optimize_side,
            "baseline_pred": base_pred,
            "optimized_pred": opt_pred,
            "delta_xpts": round(opt_pred[score_key] - base_pred[score_key], 4),
            "swaps": swaps_made,
            "baseline_xi": [self.state.player_names.get(pid, pid) for pid in (base_h if optimize_side == "home" else base_a)],
            "optimized_xi": [self.state.player_names.get(pid, pid) for pid in best_xi],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train rich Spielfeld model or run Best-XI What-If simulator.")
    ap.add_argument("--train", action="store_true", help="Build rich features, run ablation, train & save model")
    ap.add_argument("--home", type=str, help="Home team slug (e.g. bayern)")
    ap.add_argument("--away", type=str, help="Away team slug (e.g. dortmund)")
    ap.add_argument("--optimize", choices=["home", "away"], default=None, help="Optimize starting XI for side")
    args = ap.parse_args()

    if args.train or not MODEL_PATH.exists():
        train_and_save()

    if args.home and args.away:
        eng = LineupWhatIfEngine.load()
        if args.optimize:
            res = eng.find_best_xi(args.home, args.away, optimize_side=args.optimize)
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            res = eng.predict_match(args.home, args.away)
            print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
