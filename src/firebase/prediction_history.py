"""User-scoped Firestore storage for prediction summaries (never raw flows)."""
from __future__ import annotations

from typing import Any

from src.firebase.authentication import verify_id_token
from src.firebase.firebase_config import get_firebase_admin_app


class PredictionHistoryError(RuntimeError):
    """Raised when a prediction summary cannot be stored or retrieved."""


def get_firestore_client() -> Any:
    try:
        from firebase_admin import firestore

        return firestore.client(app=get_firebase_admin_app())
    except Exception as error:
        raise PredictionHistoryError(
            "Cloud Firestore is unavailable. Check Firebase Admin credentials and connection."
        ) from error


def _verified_uid(id_token: str) -> str:
    identity = verify_id_token(id_token)
    uid = identity.get("uid")
    if not isinstance(uid, str) or not uid:
        raise PredictionHistoryError("The authenticated user could not be verified.")
    return uid


def save_prediction_summary(id_token: str, summary: dict[str, Any]) -> str:
    """Atomically save one compact scan record beneath the verified user's UID."""
    uid = _verified_uid(id_token)
    try:
        total_flows = int(summary["total_flows"])
        benign_flows = int(summary["benign_flows"])
        malicious_flows = int(summary["malicious_flows"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Prediction summary must contain valid flow counts.") from error

    if min(total_flows, benign_flows, malicious_flows) < 0:
        raise ValueError("Prediction counts cannot be negative.")
    if benign_flows + malicious_flows != total_flows:
        raise ValueError("Benign and malicious counts must equal the total flow count.")
    if total_flows == 0:
        raise ValueError("A prediction summary must contain at least one flow.")

    prediction_class = "MIXED"
    if benign_flows == total_flows:
        prediction_class = "BENIGN"
    elif malicious_flows == total_flows:
        prediction_class = "MALICIOUS"

    record = {
        "user_id": uid,
        "total_flows": total_flows,
        "benign_flows": benign_flows,
        "malicious_flows": malicious_flows,
        "predicted_class": prediction_class,
        "attack_category": summary.get("attack_category"),
        "algorithm": str(summary.get("algorithm", "Unknown"))[:100],
        "model_name": str(summary.get("model_name", "Unknown"))[:200],
        "model_version": str(summary.get("model_version", "Unknown"))[:100],
        "prediction_summary": {
            "benign_fraction": benign_flows / total_flows,
            "malicious_fraction": malicious_flows / total_flows,
            "attack_category_available": bool(summary.get("attack_category")),
        },
    }

    try:
        from firebase_admin import firestore

        db = get_firestore_client()
        user_ref = db.collection("users").document(uid)
        history_ref = user_ref.collection("prediction_history").document()
        batch = db.batch()
        batch.set(history_ref, {**record, "prediction_timestamp": firestore.SERVER_TIMESTAMP})
        batch.set(
            user_ref,
            {
                "total_scans": firestore.Increment(1),
                "total_flows": firestore.Increment(total_flows),
                "total_benign_predictions": firestore.Increment(benign_flows),
                "total_malicious_predictions": firestore.Increment(malicious_flows),
                "updated_at": firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
        batch.commit()
        return history_ref.id
    except (ValueError, PredictionHistoryError):
        raise
    except Exception as error:
        raise PredictionHistoryError(
            "The prediction completed, but its summary could not be saved to Firestore."
        ) from error


def get_dashboard_data(id_token: str, history_limit: int = 100) -> dict[str, Any]:
    """Return aggregate counters and recent history for the verified user only."""
    uid = _verified_uid(id_token)
    try:
        db = get_firestore_client()
        user_ref = db.collection("users").document(uid)
        profile = user_ref.get()
        stats = profile.to_dict() if profile.exists else {}
        history_query = (
            user_ref.collection("prediction_history")
            .order_by("prediction_timestamp", direction="DESCENDING")
            .limit(max(1, min(int(history_limit), 500)))
        )
        history = []
        for document in history_query.stream():
            row = document.to_dict()
            row["prediction_id"] = document.id
            history.append(row)
        return {
            "stats": {
                "total_scans": int(stats.get("total_scans", 0)),
                "total_flows": int(stats.get("total_flows", 0)),
                "total_benign_predictions": int(
                    stats.get("total_benign_predictions", 0)
                ),
                "total_malicious_predictions": int(
                    stats.get("total_malicious_predictions", 0)
                ),
            },
            "history": history,
        }
    except PredictionHistoryError:
        raise
    except Exception as error:
        raise PredictionHistoryError(
            "Could not retrieve your prediction history from Firestore."
        ) from error
