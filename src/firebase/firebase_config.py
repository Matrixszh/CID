"""Load Firebase configuration and lazily initialize the Admin SDK."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
except ImportError:
    pass


class FirebaseConfigurationError(RuntimeError):
    """Raised when Firebase is not configured or cannot be initialized."""


_ADMIN_APP: Any | None = None
_ADMIN_APP_LOCK = threading.Lock()


def get_firebase_setting(environment_name: str, secret_name: str | None = None) -> Any | None:
    """Read a value from the environment, then from Streamlit secrets."""
    value = os.getenv(environment_name)
    if value:
        return value

    project_root = Path(__file__).resolve().parents[2]
    secret_files = (
        project_root / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    )
    if not any(path.is_file() for path in secret_files):
        return None

    try:
        import streamlit as st

        firebase_secrets = st.secrets.get("firebase", {})
        if secret_name:
            value = firebase_secrets.get(secret_name)
            if value:
                return value
    except (OSError, RuntimeError, ValueError) as error:
        raise FirebaseConfigurationError(
            "Could not load Streamlit secrets. Check the secrets.toml format."
        ) from error
    return None


def get_firebase_web_api_key() -> str:
    """Return the Firebase project's public web API key for Auth REST calls."""
    value = get_firebase_setting("FIREBASE_WEB_API_KEY", "web_api_key")
    if not isinstance(value, str) or not value.strip():
        raise FirebaseConfigurationError(
            "Firebase Authentication is not configured. Set FIREBASE_WEB_API_KEY "
            "or firebase.web_api_key in Streamlit secrets."
        )
    return value.strip()


def _service_account_data() -> tuple[dict[str, Any] | None, str | None]:
    raw_json = get_firebase_setting("FIREBASE_SERVICE_ACCOUNT_JSON", "service_account_json")
    if isinstance(raw_json, dict):
        return raw_json, None
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as error:
            raise FirebaseConfigurationError(
                "FIREBASE_SERVICE_ACCOUNT_JSON must contain valid JSON."
            ) from error
        if not isinstance(parsed, dict):
            raise FirebaseConfigurationError(
                "FIREBASE_SERVICE_ACCOUNT_JSON must contain a JSON object."
            )
        return parsed, None

    account_path = get_firebase_setting(
        "FIREBASE_SERVICE_ACCOUNT_PATH", "service_account_path"
    )
    if account_path:
        path = Path(str(account_path)).expanduser()
        if not path.is_file():
            raise FirebaseConfigurationError(
                "The configured Firebase service-account file could not be found."
            )
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise FirebaseConfigurationError(
                "The configured Firebase service-account file is not valid JSON."
            ) from error
        return parsed, str(path)
    return None, None


def get_firebase_project_id() -> str:
    project_id = get_firebase_setting("FIREBASE_PROJECT_ID", "project_id")
    if project_id and str(project_id).strip():
        return str(project_id).strip()

    service_account, _ = _service_account_data()
    if service_account and service_account.get("project_id"):
        return str(service_account["project_id"])
    raise FirebaseConfigurationError(
        "Firebase project ID is missing. Set FIREBASE_PROJECT_ID "
        "or firebase.project_id in Streamlit secrets."
    )


def get_firebase_admin_app() -> Any:
    """Initialize Firebase Admin once; credentials are never logged or embedded."""
    global _ADMIN_APP
    if _ADMIN_APP is not None:
        return _ADMIN_APP

    with _ADMIN_APP_LOCK:
        if _ADMIN_APP is not None:
            return _ADMIN_APP
        try:
            import firebase_admin
            from firebase_admin import credentials

            project_id = get_firebase_project_id()
            service_account, account_path = _service_account_data()
            if service_account is not None:
                credential = credentials.Certificate(service_account)
            elif account_path:
                credential = credentials.Certificate(account_path)
            else:
                # Supports GOOGLE_APPLICATION_CREDENTIALS and managed runtimes.
                credential = credentials.ApplicationDefault()

            try:
                app = firebase_admin.get_app()
            except ValueError:
                app = firebase_admin.initialize_app(
                    credential, options={"projectId": project_id}
                )
            _ADMIN_APP = app
            return app
        except FirebaseConfigurationError:
            raise
        except ImportError as error:
            raise FirebaseConfigurationError(
                "Firebase Admin SDK is unavailable. Install the project requirements."
            ) from error
        except Exception as error:
            raise FirebaseConfigurationError(
                "Firebase Admin could not be initialized. Check the project ID and "
                "server-side credentials."
            ) from error
