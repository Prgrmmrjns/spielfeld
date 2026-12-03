"""Multi-league stacked & calibrated ensemble + Global Best-XI What-If Engine.

Trains three diverse model families on ~10,000+ Top-5 Europe + 2. Bundesliga
matches (with Bundesliga sample-weighted 3.0x) and evaluates strictly on
Bundesliga (``ger.1``) walk-forward out-of-fold predictions:
  1. Regularized LightGBM (shallow trees, strong L2 + feature subsampling)
  2. HistGradientBoostingClassifier
  3. L2-Regularized Multinomial Logistic Regression (standardized + imputed)
  4. Calibrated probability ensemble (optimal blend weights + temperature
     scaling fit strictly on prior seasons, zero leakage)
  5. Optional post-hoc market blend with bookmaker implied probabilities.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.features.global_features import (
    GLOBAL_FEATURE_GROUPS,
    GlobalFootballState,
    all_global_feature_columns,
    build_global_feature_matrix,
)
from pipeline.paths import ARTIFACTS, MODELS
from pipeline.team_map import DISPLAY_NAMES

ENSEMBLE_PATH = MODELS / "global_ensemble.joblib"
GLOBAL_STATE_PATH = MODELS / "global_state.joblib"
GLOBAL_REPORT_PATH = ARTIFACTS / "global_ensemble_report.json"

LGB_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "learning_rate": 0.025,
    "num_leaves": 12,
    "max_depth": 4,
    "min_child_samples": 45,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_alpha": 2.0,
    "reg_lambda": 8.0,
    "n_estimators": 350,
    "random_state": 42,
    "verbose": -1,
}


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(3)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _temp_scale(probs: np.ndarray, temp: float) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p) / max(temp, 0.2)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def _fit_models(X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray) -> dict[str, Any]:
    clf_lgb = lgb.LGBMClassifier(**LGB_PARAMS)
    clf_lgb.fit(X, y, sample_weight=sample_weight)

    clf_hgb = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.03,
        max_depth=4,
        min_samples_leaf=45,
        l2_regularization=8.0,
        random_state=42,
    )
    clf_hgb.fit(X, y, sample_weight=sample_weight)

    clf_lr = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=0.05, max_iter=1000)),
        ]
    )
    clf_lr.fit(X, y, lr__sample_weight=sample_weight)

    return {"lgb": clf_lgb, "hgb": clf_hgb, "lr": clf_lr}


def _predict_models(models: dict[str, Any], X: pd.DataFrame) -> dict[str, np.ndarray]:
    return {name: m.predict_proba(X) for name, m in models.items()}


def _blend_probs(preds: dict[str, np.ndarray], weights: tuple[float, float, float], temp: float = 1.0) -> np.ndarray:
    w1, w2, w3 = weights
    p = w1 * preds["lgb"] + w2 * preds["hgb"] + w3 * preds["lr"]
    return _temp_scale(p, temp)


def _fit_ensemble_weights(
    preds: dict[str, np.ndarray], y: np.ndarray
) -> tuple[tuple[float, float, float], float]:
    """Optimize simplex weights (w_lgb, w_hgb, w_lr) + temperature on validation predictions."""
    def loss_fn(params: np.ndarray) -> float:
        raw_w = np.exp(params[:3] - np.max(params[:3]))
        w = raw_w / raw_w.sum()
        temp = float(np.exp(params[3]))
        p = _blend_probs(preds, (float(w[0]), float(w[1]), float(w[2])), temp)
        return float(log_loss(y, p, labels=[0, 1, 2]))

    res = minimize(loss_fn, x0=np.array([0.0, 0.0, 0.0, 0.0]), method="Nelder-Mead")
    raw_w = np.exp(res.x[:3] - np.max(res.x[:3]))
    w = raw_w / raw_w.sum()
    temp = float(np.clip(np.exp(res.x[3]), 0.5, 2.5))
    return (float(w[0]), float(w[1]), float(w[2])), temp


def walk_forward_bundesliga(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Train on all 6 leagues strictly prior to test season; evaluate strictly on Bundesliga."""
    bl_seasons = sorted(df.loc[df["competition"] == "ger.1", "season_year"].unique())
    # Start evaluating from the 3rd season onward so we have >= 2 full seasons (~4,000+ matches) to train on
    eval_seasons = [s for s in bl_seasons if s >= bl_seasons[min(2, len(bl_seasons) - 1)]]

    oof_rows: list[pd.DataFrame] = []
    per_season: dict[str, Any] = {}
    learned_weights: tuple[float, float, float] = (0.40, 0.30, 0.30)
    learned_temp: float = 1.0

    for test_s in eval_seasons:
        tr_mask = df["season_year"] < test_s
        te_mask = (df["competition"] == "ger.1") & (df["season_year"] == test_s)
        if tr_mask.sum() < 500 or te_mask.sum() < 10:
            continue

        X_tr = df.loc[tr_mask, feature_cols]
        y_tr = df.loc[tr_mask, "y"].astype(int).values
        w_tr = df.loc[tr_mask, "sample_weight"].values

        X_te = df.loc[te_mask, feature_cols]
        y_te = df.loc[te_mask, "y"].astype(int).values

        # Calibrate ensemble weights on the most recent training season (strictly < test_s)
        cal_s = test_s - 1
        sub_tr = tr_mask & (df["season_year"] < cal_s)
        sub_cal = (df["competition"] == "ger.1") & (df["season_year"] == cal_s)
        if sub_tr.sum() >= 500 and sub_cal.sum() >= 50:
            cal_models = _fit_models(
                df.loc[sub_tr, feature_cols],
                df.loc[sub_tr, "y"].astype(int).values,
                df.loc[sub_tr, "sample_weight"].values,
            )
            cal_preds = _predict_models(cal_models, df.loc[sub_cal, feature_cols])
            learned_weights, learned_temp = _fit_ensemble_weights(
                cal_preds, df.loc[sub_cal, "y"].astype(int).values
            )

        models = _fit_models(X_tr, y_tr, w_tr)
        preds = _predict_models(models, X_te)
        p_ens = _blend_probs(preds, learned_weights, learned_temp)
        p_pois = df.loc[te_mask, ["pois_p_home", "pois_p_draw", "pois_p_away"]].values

        per_season[str(test_s)] = {
            "n_train": int(tr_mask.sum()),
            "n_test_bl": int(te_mask.sum()),
            "ens_log_loss": round(float(log_loss(y_te, p_ens, labels=[0, 1, 2])), 4),
            "ens_brier": round(_brier(y_te, p_ens), 4),
            "ens_accuracy": round(float(accuracy_score(y_te, p_ens.argmax(axis=1))), 4),
            "lgb_log_loss": round(float(log_loss(y_te, preds["lgb"], labels=[0, 1, 2])), 4),
            "hgb_log_loss": round(float(log_loss(y_te, preds["hgb"], labels=[0, 1, 2])), 4),
            "lr_log_loss": round(float(log_loss(y_te, preds["lr"], labels=[0, 1, 2])), 4),
            "pois_log_loss": round(float(log_loss(y_te, p_pois, labels=[0, 1, 2])), 4),
            "weights": [round(x, 3) for x in learned_weights],
            "temp": round(learned_temp, 3),
        }

        chunk = df.loc[te_mask, ["espn_event_id", "season_year", "home_slug", "away_slug", "y"]].copy()
        for k, arr in [("ens", p_ens), ("lgb", preds["lgb"]), ("hgb", preds["hgb"]), ("lr", preds["lr"]), ("pois", p_pois)]:
            chunk[f"{k}_h"] = arr[:, 0]
            chunk[f"{k}_d"] = arr[:, 1]
            chunk[f"{k}_a"] = arr[:, 2]
        if "imp_home" in df.columns:
            chunk["imp_home"] = df.loc[te_mask, "imp_home"].values
            chunk["imp_draw"] = df.loc[te_mask, "imp_draw"].values
            chunk["imp_away"] = df.loc[te_mask, "imp_away"].values
        oof_rows.append(chunk)

    oof = pd.concat(oof_rows, ignore_index=True)
    y_all = oof["y"].astype(int).values

    summary: dict[str, Any] = {
        "n_oof_bundesliga": int(len(oof)),
        "eval_seasons": [int(s) for s in eval_seasons],
        "final_weights_lgb_hgb_lr": [round(x, 3) for x in learned_weights],
        "final_temp": round(learned_temp, 3),
        "models": {},
        "per_season": per_season,
    }
    for k in ("ens", "lgb", "hgb", "lr", "pois"):
        p = oof[[f"{k}_h", f"{k}_d", f"{k}_a"]].values
        summary["models"][k] = {
            "log_loss": round(float(log_loss(y_all, p, labels=[0, 1, 2])), 4),
            "brier": round(_brier(y_all, p), 4),
            "accuracy": round(float(accuracy_score(y_all, p.argmax(axis=1))), 4),
        }

    # Market blend check on Bundesliga OOF rows with odds
    if "imp_home" in oof.columns:
        has_o = oof["imp_home"].notna() & oof["imp_draw"].notna() & oof["imp_away"].notna()
        if has_o.sum() > 20:
            yo = oof.loc[has_o, "y"].astype(int).values
            pm = oof.loc[has_o, ["imp_home", "imp_draw", "imp_away"]].values
            pe = oof.loc[has_o, ["ens_h", "ens_d", "ens_a"]].values
            summary["bookmaker"] = {
                "n": int(has_o.sum()),
                "log_loss": round(float(log_loss(yo, pm, labels=[0, 1, 2])), 4),
                "brier": round(_brier(yo, pm), 4),
                "accuracy": round(float(accuracy_score(yo, pm.argmax(axis=1))), 4),
            }
            best_a, best_ll = 0.8, 99.0
            for a in np.linspace(0.0, 1.0, 41):
                ll = float(log_loss(yo, a * pm + (1.0 - a) * pe, labels=[0, 1, 2]))
                if ll < best_ll:
                    best_ll, best_a = ll, float(a)
            p_blend = best_a * pm + (1.0 - best_a) * pe
            summary["ensemble_market_blend"] = {
                "alpha_market": round(best_a, 3),
                "log_loss": round(best_ll, 4),
                "brier": round(_brier(yo, p_blend), 4),
                "accuracy": round(float(accuracy_score(yo, p_blend.argmax(axis=1))), 4),
            }

    return summary


def train_global_ensemble(seasons: list[int] | None = None, incremental: bool = True) -> dict[str, Any]:
    t0 = time.time()
    seasons = seasons or [2021, 2022, 2023, 2024, 2025, 2026]
    df, state = build_global_feature_matrix(seasons=seasons, incremental=incremental, save=True)
    feature_cols = all_global_feature_columns()

    print(f"[ensemble] Training set: {len(df)} league matches ({(df['competition'] == 'ger.1').sum()} Bundesliga), {len(feature_cols)} features")
    wf = walk_forward_bundesliga(df, feature_cols)

    # Fit final production ensemble on ALL finished league matches
    final_models = _fit_models(df[feature_cols], df["y"].astype(int).values, df["sample_weight"].values)
    weights = tuple(wf["final_weights_lgb_hgb_lr"])
    temp = float(wf["final_temp"])

    importances = sorted(
        zip(feature_cols, final_models["lgb"].feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )

    joblib.dump(
        {"models": final_models, "feature_cols": feature_cols, "weights": weights, "temp": temp},
        ENSEMBLE_PATH,
    )
    joblib.dump(state, GLOBAL_STATE_PATH)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_league_matches": int(len(df)),
        "n_bundesliga_matches": int((df["competition"] == "ger.1").sum()),
        "competitions": df["competition"].value_counts().to_dict(),
        "n_features": len(feature_cols),
        "n_players_tracked": len(state.player_hist),
        "n_teammate_pairs": len(state.duo_stats),
        "n_pvp_pairs": len(state.pvp_stats),
        "walk_forward_bundesliga": wf,
        "top_25_lgb_features": [{"feature": f, "importance": int(imp)} for f, imp in importances[:25]],
    }
    GLOBAL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[ensemble] Walk-forward Bundesliga OOF:", json.dumps(wf["models"], indent=2))
    if "bookmaker" in wf:
        print("[ensemble] Bookmaker vs Blend:", json.dumps({"bookmaker": wf["bookmaker"], "blend": wf["ensemble_market_blend"]}, indent=2))
    print(f"[ensemble] Saved -> {ENSEMBLE_PATH} ({report['elapsed_sec']}s)")
    return report


class GlobalWhatIfEngine:
    """Best-XI & What-If simulator powered by the 10-competition calibrated ensemble."""

    def __init__(self, bundle: dict[str, Any], state: GlobalFootballState) -> None:
        self.models = bundle["models"]
        self.feature_cols = bundle["feature_cols"]
        self.weights = tuple(bundle["weights"])
        self.temp = float(bundle["temp"])
        self.state = state

    @classmethod
    def load(cls) -> "GlobalWhatIfEngine":
        return cls(joblib.load(ENSEMBLE_PATH), joblib.load(GLOBAL_STATE_PATH))

    def squad_pool(self, team_slug: str, lookback_days: int = 180, top_k: int = 22) -> list[dict[str, Any]]:
        latest = max(self.state.last_played.values()) if self.state.last_played else pd.Timestamp.now()
        cutoff = latest - pd.Timedelta(days=lookback_days)
        pool = []
        for pid, hist in self.state.player_hist.items():
            if self.state.player_last_club.get(pid) != team_slug:
                continue
            rm = sum(h["mins"] for h in hist if h["kickoff"] >= cutoff and not h["is_intl"])
            if rm <= 0:
                continue
            pool.append(
                {
                    "player_id": pid,
                    "player_name": self.state.player_names.get(pid, pid),
                    "position_group": self.state.player_positions.get(pid, "MID"),
                    "recent_mins": rm,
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
        out = [p["player_id"] for p in pool if p["position_group"] != "GK"]
        return (gks[:1] + out[:10])[:11]

    def predict_match(
        self,
        home_slug: str,
        away_slug: str,
        home_xi: list[str] | None = None,
        away_xi: list[str] | None = None,
        kickoff: pd.Timestamp | None = None,
        season_year: int = 2026,
    ) -> dict[str, Any]:
        h_xi = home_xi or self.default_xi(home_slug)
        a_xi = away_xi or self.default_xi(away_slug)
        ko = kickoff or (max(self.state.last_played.values()) + pd.Timedelta(days=7))
        hf = self.state.formation_hist[home_slug][-1] if self.state.formation_hist[home_slug] else None
        af = self.state.formation_hist[away_slug][-1] if self.state.formation_hist[away_slug] else None

        feats = self.state.extract_match_features(
            competition="ger.1",
            home_slug=home_slug,
            away_slug=away_slug,
            kickoff=ko,
            season_year=season_year,
            home_xi=h_xi,
            away_xi=a_xi,
            home_formation=hf,
            away_formation=af,
        )
        X = pd.DataFrame([feats])[self.feature_cols]
        preds = _predict_models(self.models, X)
        probs = _blend_probs(preds, self.weights, self.temp)[0]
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
                "exp_goals": f"{feats['exp_hg']:.2f} - {feats['exp_ag']:.2f}",
                "xi_ga_p90_diff": round(feats["xi_ga_p90_diff"], 3),
                "xi_chem_ppg_home": round(feats["xi_chem_ppg_home"], 3),
                "xi_chem_ppg_away": round(feats["xi_chem_ppg_away"], 3),
                "xi_pvp_win_rate_home": round(feats["xi_pvp_win_rate_home"], 3),
                "xi_pvp_known_pairs": int(feats["xi_pvp_known_pairs"]),
                "xi_mins_14d_home": int(feats["xi_mins_14d_home"]),
                "xi_intl_mins_14d_home": int(feats["xi_intl_mins_14d_home"]),
            },
        }

    def find_best_xi(self, home_slug: str, away_slug: str, optimize_side: str = "home", max_rounds: int = 2) -> dict[str, Any]:
        target = home_slug if optimize_side == "home" else away_slug
        pool = self.squad_pool(target, top_k=22)
        base_h, base_a = self.default_xi(home_slug), self.default_xi(away_slug)
        base_pred = self.predict_match(home_slug, away_slug, base_h, base_a)
        best_xi = list(base_h if optimize_side == "home" else base_a)
        score_key = "xpts_home" if optimize_side == "home" else "xpts_away"
        best_score = base_pred[score_key]

        pos_map = {p["player_id"]: p["position_group"] for p in pool}
        pool_ids = [p["player_id"] for p in pool]
        swaps = []
        for _ in range(max_rounds):
            improved = False
            for idx in range(len(best_xi)):
                p_out = best_xi[idx]
                p_out_pos = pos_map.get(p_out, self.state.player_positions.get(p_out, "MID"))
                best_cand, best_cand_score = None, best_score
                for p_in in pool_ids:
                    if p_in in best_xi or (p_out_pos == "GK") != (pos_map.get(p_in, "MID") == "GK"):
                        continue
                    cand = list(best_xi)
                    cand[idx] = p_in
                    pr = self.predict_match(
                        home_slug, away_slug,
                        cand if optimize_side == "home" else base_h,
                        base_a if optimize_side == "home" else cand,
                    )
                    if pr[score_key] > best_cand_score + 1e-4:
                        best_cand_score, best_cand = pr[score_key], p_in
                if best_cand is not None:
                    swaps.append({
                        "out": self.state.player_names.get(p_out, p_out),
                        "in": self.state.player_names.get(best_cand, best_cand),
                        "delta_xpts": round(best_cand_score - best_score, 4),
                    })
                    best_xi[idx] = best_cand
                    best_score = best_cand_score
                    improved = True
            if not improved:
                break

        opt_pred = self.predict_match(
            home_slug, away_slug,
            best_xi if optimize_side == "home" else base_h,
            base_a if optimize_side == "home" else best_xi,
        )
        return {
            "target_team": DISPLAY_NAMES.get(target, target),
            "side": optimize_side,
            "baseline_pred": base_pred,
            "optimized_pred": opt_pred,
            "delta_xpts": round(opt_pred[score_key] - base_pred[score_key], 4),
            "swaps": swaps,
            "optimized_xi": [self.state.player_names.get(pid, pid) for pid in best_xi],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train multi-league Spielfeld ensemble or run Best-XI What-If.")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--incremental", action="store_true", default=True)
    ap.add_argument("--seasons", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--home", type=str)
    ap.add_argument("--away", type=str)
    ap.add_argument("--optimize", choices=["home", "away"], default=None)
    args = ap.parse_args()

    if args.train or not ENSEMBLE_PATH.exists():
        train_global_ensemble(seasons=args.seasons, incremental=args.incremental)

    if args.home and args.away:
        eng = GlobalWhatIfEngine.load()
        res = eng.find_best_xi(args.home, args.away, optimize_side=args.optimize) if args.optimize else eng.predict_match(args.home, args.away)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
