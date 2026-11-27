"""Firebase email/password Authentication using its Identity Toolkit REST API."""
from __future__ import annotations

import re
from typing import Any

import requests

from src.firebase.firebase_config import (
    FirebaseConfigurationError,
    get_firebase_admin_app,
    get_firebase_web_api_key,
)


class FirebaseAuthenticationError(RuntimeError):
    """An authentication failure with a safe, user-facing message."""


_EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_AUTH_ERRORS = {
    "EMAIL_EXISTS": "An account with this email already exists.",
    "INVALID_EMAIL": "Enter a valid email address.",
    "INVALID_LOGIN_CREDENTIALS": "The email or password is incorrect.",
    "EMAIL_NOT_FOUND": "The email or password is incorrect.",
    "INVALID_PASSWORD": "The email or password is incorrect.",
    "USER_DISABLED": "This account has been disabled. Contact the administrator.",
    "WEAK_PASSWORD": "Choose a stronger password that meets the Firebase project's password policy.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Wait a while and try again.",
    "OPERATION_NOT_ALLOWED": "Email/password sign-in is not enabled for this Firebase project.",
    "API_KEY_INVALID": "Firebase Authentication configuration is invalid.",
}


def validate_email_password(email: str, password: str) -> None:
    if not _EMAIL_PATTERN.fullmatch(email.strip()):
        raise FirebaseAuthenticationError("Enter a valid email address.")
    if len(password) < 6:
        raise FirebaseAuthenticationError("Password must contain at least 6 characters.")


def _post_identity_toolkit(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        api_key = get_firebase_web_api_key()
    except FirebaseConfigurationError as error:
        raise FirebaseAuthenticationError(str(error)) from error

    url = f"https://identitytoolkit.googleapis.com/v1/{endpoint}?key={api_key}"
    try:
        response = requests.post(url, json=payload, timeout=12)
    except requests.RequestException as error:
        raise FirebaseAuthenticationError(
            "Firebase Authentication is temporarily unavailable. Please try again."
        ) from error

    try:
        body = response.json()
    except ValueError:
        body = {}

    if not response.ok:
        error_body = body.get("error", {}) if isinstance(body, dict) else {}
        error_code = str(error_body.get("message", "")).split(":", maxsplit=1)[0].strip()
        message = _AUTH_ERRORS.get(
            error_code, "Authentication failed. Check your details and try again."
        )
        raise FirebaseAuthenticationError(message)

    if not isinstance(body, dict):
        raise FirebaseAuthenticationError("Firebase returned an invalid authentication response.")
    return body


def _session_from_response(body: dict[str, Any]) -> dict[str, Any]:
    required = ("localId", "idToken", "refreshToken", "expiresIn")
    if any(not body.get(key) for key in required):
        raise FirebaseAuthenticationError("Firebase returned an incomplete authentication response.")
    return {
        "uid": str(body["localId"]),
        "email": str(body.get("email", "")),
        "id_token": str(body["idToken"]),
        "refresh_token": str(body["refreshToken"]),
        "expires_in": int(body["expiresIn"]),
    }


def register_user(email: str, password: str) -> dict[str, Any]:
    validate_email_password(email, password)
    body = _post_identity_toolkit(
        "accounts:signUp",
        {"email": email.strip(), "password": password, "returnSecureToken": True},
    )
    return _session_from_response(body)


def login_user(email: str, password: str) -> dict[str, Any]:
    validate_email_password(email, password)
    body = _post_identity_toolkit(
        "accounts:signInWithPassword",
        {"email": email.strip(), "password": password, "returnSecureToken": True},
    )
    return _session_from_response(body)


def refresh_user_session(refresh_token: str) -> dict[str, Any]:
    if not refresh_token:
        raise FirebaseAuthenticationError("Your session has expired. Please sign in again.")
    try:
        api_key = get_firebase_web_api_key()
    except FirebaseConfigurationError as error:
        raise FirebaseAuthenticationError(str(error)) from error

    url = f"https://securetoken.googleapis.com/v1/token?key={api_key}"
    try:
        response = requests.post(
            url,
            data={"grant_type": "refresh_token", "refresh_token": refresh_token},
            timeout=12,
        )
    except requests.RequestException as error:
        raise FirebaseAuthenticationError(
            "Firebase Authentication is temporarily unavailable. Please sign in again."
        ) from error

    try:
        body = response.json()
    except ValueError:
        body = {}
    if not response.ok or not isinstance(body, dict):
        raise FirebaseAuthenticationError("Your session has expired. Please sign in again.")

    required = ("user_id", "id_token", "refresh_token", "expires_in")
    if any(not body.get(key) for key in required):
        raise FirebaseAuthenticationError("Your session has expired. Please sign in again.")
    return {
        "uid": str(body["user_id"]),
        "email": "",
        "id_token": str(body["id_token"]),
        "refresh_token": str(body["refresh_token"]),
        "expires_in": int(body["expires_in"]),
    }


def verify_id_token(id_token: str) -> dict[str, Any]:
    """Verify a Firebase ID token with Admin SDK before privileged data access."""
    if not id_token:
        raise FirebaseAuthenticationError("Please sign in to continue.")
    try:
        from firebase_admin import auth as admin_auth

        decoded = admin_auth.verify_id_token(
            id_token, app=get_firebase_admin_app(), check_revoked=True
        )
        uid = decoded.get("uid")
        if not isinstance(uid, str) or not uid:
            raise FirebaseAuthenticationError("The authenticated user could not be verified.")
        return {"uid": uid, "email": decoded.get("email", "")}
    except FirebaseAuthenticationError:
        raise
    except FirebaseConfigurationError as error:
        raise FirebaseAuthenticationError(str(error)) from error
    except Exception as error:
        error_name = type(error).__name__
        if error_name in {"ExpiredIdTokenError", "RevokedIdTokenError"}:
            message = "Your Firebase session has expired or been revoked. Please sign in again."
        elif error_name == "InvalidIdTokenError":
            message = (
                "Firebase rejected this ID token. Sign in again and check that the "
                "Web API key and Admin credentials belong to the same Firebase project."
            )
        elif error_name in {"PermissionDenied", "Forbidden"}:
            message = (
                "Firebase Admin credentials lack permission to verify users or access "
                "Firestore. Check the service-account IAM roles."
            )
        elif error_name == "CertificateFetchError":
            message = "Firebase could not retrieve its token verification keys. Check network access."
        else:
            message = "Your Firebase session could not be verified. Please sign in again."
        raise FirebaseAuthenticationError(message) from error
