"""Offline tests for Firebase input validation and user-scoped history writes."""
from __future__ import annotations

import sys
import types
import unittest
from typing import Any
from unittest.mock import Mock, patch

from src.firebase.authentication import (
    FirebaseAuthenticationError,
    login_user,
    register_user,
    validate_email_password,
    verify_id_token,
)
from src.firebase.firebase_config import FirebaseConfigurationError
from src.firebase.prediction_history import get_dashboard_data, save_prediction_summary


class FakeDocumentReference:
    def __init__(self, document_id: str, path: str):
        self.id = document_id
        self.path = path
        self.children = {}

    def collection(self, name: str) -> Any:
        return FakeCollection(f"{self.path}/{name}", self)

    def document(self, document_id: str | None = None):
        if document_id is None:
            document_id = "generated-prediction-id"
        return FakeDocumentReference(document_id, f"{self.path}/{document_id}")


class FakeCollection:
    def __init__(self, path: str, parent=None):
        self.path = path
        self.parent = parent

    def document(self, document_id: str | None = None):
        if document_id is None:
            document_id = "generated-prediction-id"
        return FakeDocumentReference(document_id, f"{self.path}/{document_id}")


class FakeBatch:
    def __init__(self):
        self.writes = []
        self.committed = False

    def set(self, reference, payload, merge=False):
        self.writes.append((reference, payload, merge))

    def commit(self):
        self.committed = True


class FakeFirestore:
    SERVER_TIMESTAMP = object()

    @staticmethod
    def Increment(value):
        return ("increment", value)


class FakeHistoryQuery:
    def order_by(self, field, direction=None):
        self.ordering = (field, direction)
        return self

    def limit(self, count):
        self.limit_count = count
        return self

    def stream(self):
        return [
            types.SimpleNamespace(
                id="scan-1",
                to_dict=lambda: {
                    "user_id": "verified-user",
                    "total_flows": 4,
                    "benign_flows": 3,
                    "malicious_flows": 1,
                },
            )
        ]


class FakeUserDocument(FakeDocumentReference):
    def get(self):
        return types.SimpleNamespace(
            exists=True,
            to_dict=lambda: {
                "total_scans": 1,
                "total_flows": 4,
                "total_benign_predictions": 3,
                "total_malicious_predictions": 1,
            },
        )

    def collection(self, name: str) -> Any:
        self.children[name] = name
        return FakeHistoryQuery()


class FirebaseIntegrationTests(unittest.TestCase):
    def test_authentication_validation_rejects_invalid_email_and_short_password(self):
        with self.assertRaises(FirebaseAuthenticationError):
            validate_email_password("not-an-email", "password123")
        with self.assertRaises(FirebaseAuthenticationError):
            validate_email_password("analyst@example.org", "short")

    @patch("src.firebase.authentication.get_firebase_admin_app")
    def test_token_verification_surfaces_safe_admin_configuration_error(self, get_admin_app):
        get_admin_app.side_effect = FirebaseConfigurationError(
            "The configured Firebase service-account file could not be found."
        )
        fake_admin = types.SimpleNamespace(auth=Mock())
        with patch.dict(sys.modules, {"firebase_admin": fake_admin}):
            with self.assertRaisesRegex(
                FirebaseAuthenticationError,
                "configured Firebase service-account file could not be found",
            ) as raised:
                verify_id_token("test-id-token")
        self.assertNotIn("private key", str(raised.exception).lower())
        self.assertNotIn(".json", str(raised.exception).lower())

    @patch("src.firebase.authentication._post_identity_toolkit")
    def test_registration_returns_authenticated_session(self, post):
        post.return_value = {
            "localId": "new-user",
            "email": "new@example.org",
            "idToken": "id-token",
            "refreshToken": "refresh-token",
            "expiresIn": "3600",
        }
        session = register_user("new@example.org", "securepass")
        self.assertEqual(session["uid"], "new-user")
        self.assertEqual(session["email"], "new@example.org")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "accounts:signUp")

    @patch("src.firebase.authentication.requests.post")
    @patch("src.firebase.authentication.get_firebase_web_api_key", return_value="test-key")
    def test_invalid_login_returns_safe_error(self, get_key, post):
        response = Mock(ok=False)
        response.json.return_value = {
            "error": {"message": "INVALID_LOGIN_CREDENTIALS: private detail"}
        }
        post.return_value = response
        with self.assertRaisesRegex(
            FirebaseAuthenticationError, "email or password is incorrect"
        ):
            login_user("analyst@example.org", "password123")
        self.assertNotIn("private detail", str(post.call_args))

    @patch("src.firebase.authentication._post_identity_toolkit")
    def test_login_returns_session_without_exposing_password(self, post):
        post.return_value = {
            "localId": "uid-123",
            "email": "analyst@example.org",
            "idToken": "token-value",
            "refreshToken": "refresh-value",
            "expiresIn": "3600",
        }
        session = login_user("analyst@example.org", "password123")
        self.assertEqual(session["uid"], "uid-123")
        self.assertEqual(session["expires_in"], 3600)
        self.assertNotIn("password", session)
        post.assert_called_once()

    @patch("src.firebase.prediction_history.verify_id_token")
    @patch("src.firebase.prediction_history.get_firestore_client")
    def test_summary_write_uses_only_verified_uid_and_omits_flow_data(
        self, firestore_client, verify_token
    ):
        verify_token.return_value = {"uid": "verified-user"}
        fake_batch = FakeBatch()
        fake_db = types.SimpleNamespace(
            collection=lambda name: FakeCollection(name),
            batch=lambda: fake_batch,
        )
        firestore_client.return_value = fake_db
        fake_admin = types.SimpleNamespace(firestore=FakeFirestore)

        summary = {
            "user_id": "attacker-selected-user",
            "total_flows": 5,
            "benign_flows": 3,
            "malicious_flows": 2,
            "algorithm": "Random Forest",
            "model_name": "model.joblib",
            "model_version": "version-1",
            "flow_records": [{"private": "must-not-be-saved"}],
        }
        with patch.dict(sys.modules, {"firebase_admin": fake_admin}):
            prediction_id = save_prediction_summary("valid-id-token", summary)

        self.assertEqual(prediction_id, "generated-prediction-id")
        self.assertTrue(fake_batch.committed)
        history_ref, record, _ = fake_batch.writes[0]
        user_ref, counters, merge = fake_batch.writes[1]
        self.assertEqual(history_ref.path, "users/verified-user/prediction_history/generated-prediction-id")
        self.assertEqual(user_ref.path, "users/verified-user")
        self.assertEqual(record["user_id"], "verified-user")
        self.assertEqual(record["predicted_class"], "MIXED")
        self.assertNotIn("flow_records", record)
        self.assertEqual(counters["total_scans"], ("increment", 1))
        self.assertTrue(merge)
        verify_token.assert_called_once_with("valid-id-token")

    @patch("src.firebase.prediction_history.verify_id_token")
    @patch("src.firebase.prediction_history.get_firestore_client")
    def test_dashboard_reads_only_the_verified_user_path(self, firestore_client, verify_token):
        verify_token.return_value = {"uid": "verified-user"}
        requested_ids = []

        class FakeUsers:
            def document(self, user_id):
                requested_ids.append(user_id)
                return FakeUserDocument(user_id, f"users/{user_id}")

        firestore_client.return_value = types.SimpleNamespace(
            collection=lambda name: FakeUsers()
        )
        dashboard = get_dashboard_data("valid-id-token")
        self.assertEqual(requested_ids, ["verified-user"])
        self.assertEqual(dashboard["stats"]["total_scans"], 1)
        self.assertEqual(dashboard["history"][0]["prediction_id"], "scan-1")
        verify_token.assert_called_once_with("valid-id-token")

    @patch("src.firebase.prediction_history.verify_id_token")
    def test_invalid_counts_are_rejected(self, verify_token):
        verify_token.return_value = {"uid": "verified-user"}
        with self.assertRaises(ValueError):
            save_prediction_summary(
                "valid-id-token",
                {"total_flows": 2, "benign_flows": 2, "malicious_flows": 1},
            )


if __name__ == "__main__":
    unittest.main()
