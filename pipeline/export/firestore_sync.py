"""Sync Spielfeld JSON artifacts & upcoming fixtures into Google Cloud Firestore.

Authentication (server-side / GitHub Actions):
  - Set ``FIREBASE_SERVICE_ACCOUNT_JSON`` (raw JSON string of a Firebase service
    account key) OR ``GOOGLE_APPLICATION_CREDENTIALS`` (path to key file).
  - Gracefully no-ops if credentials are not set so local runs never fail.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.paths import ARTIFACTS, ROOT

PUBLIC_DATA = ROOT / "public" / "data"

ARTIFACT_DOCS = [
    "forecasts",
    "metrics",
    "model_zoo",
    "xi_lab",
    "kickbase_scout",
    "match_autopsy",
    "player_impact",
    "track_record",
    "ablation",
    "shap_importance",
]


def _get_firestore_client():
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
    except ImportError:
        return None, "firebase-admin not installed"

    if not firebase_admin._apps:
        raw_sa = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        if raw_sa:
            cred = credentials.Certificate(json.loads(raw_sa))
            firebase_admin.initialize_app(cred)
        elif gac and Path(gac).exists():
            cred = credentials.Certificate(gac)
            firebase_admin.initialize_app(cred)
        else:
            return None, "FIREBASE_SERVICE_ACCOUNT_JSON / GOOGLE_APPLICATION_CREDENTIALS not set"
    return firestore.client(), None


def sync_to_firestore() -> dict[str, Any]:
    db, err = _get_firestore_client()
    if db is None:
        return {"status": "skipped", "reason": err}

    synced: list[str] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for name in ARTIFACT_DOCS:
        p = PUBLIC_DATA / f"{name}.json"
        if not p.exists():
            p = ARTIFACTS / f"{name}.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        # Wrap lists in a top-level dict since Firestore documents must be maps
        doc_data = payload if isinstance(payload, dict) else {"items": payload}
        doc_data["_syncedAt"] = now_iso
        db.collection("artifacts").document(name).set(doc_data)
        synced.append(name)

    # Also upsert individual upcoming fixtures into fixtures/{matchId}
    xi_path = PUBLIC_DATA / "xi_lab.json"
    n_fixtures = 0
    if xi_path.exists():
        xi = json.loads(xi_path.read_text(encoding="utf-8"))
        for fx in xi.get("fixtures") or []:
            mid = str(fx.get("matchId") or "")
            if not mid:
                continue
            db.collection("fixtures").document(mid).set({**fx, "_syncedAt": now_iso})
            n_fixtures += 1

    return {"status": "ok", "artifacts": synced, "fixtures": n_fixtures}


if __name__ == "__main__":
    print(json.dumps(sync_to_firestore(), indent=2))
