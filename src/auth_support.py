"""Server-side Supabase Auth REST integration; no dataset or admin API access.

Credentials and bearer tokens are sent only to the configured HTTPS Auth server.
Tokens stay in one Streamlit server session and are never cached or persisted.
Every protected render validates the bearer token through Supabase's /user API.
"""

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import secrets
from threading import Lock
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from uuid import UUID

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


SESSION_KEY = "auth_session"
RECOVERY_KEY = "auth_recovery_session"
NOTICE_KEY = "auth_notice"
DEFAULT_REDIRECT_URL = "http://127.0.0.1:8501"
EMAIL_FLOW_TTL = 600
_EMAIL_FLOW_LIMIT = 1000
_EMAIL_FLOWS = {}
_EMAIL_FLOW_LOCK = Lock()


class AuthError(Exception):
    """Only sanitized, deliberately chosen messages may reach the interface."""

    def __init__(self, message="Authentication could not be completed. Please try again.", *, code="auth_error"):
        super().__init__(message)
        self.code = code


class AuthConfigurationError(AuthError):
    pass


@dataclass(frozen=True)
class AuthSettings:
    url: str
    publishable_key: str = field(repr=False)
    redirect_url: str = DEFAULT_REDIRECT_URL


@dataclass(frozen=True, repr=False)
class AuthSession:
    access_token: str
    refresh_token: str
    expires_at: float
    created_at: float
    # Assigned only by a server-controlled grant, never from a callback label.
    purpose: str = "dashboard"


@dataclass(frozen=True, repr=False)
class _EmailFlow:
    project: str
    redirect: str
    email: str
    purpose: str
    verifier: str
    expires_at: float


def _email_flow(settings, email, purpose):
    """Keep one-use PKCE evidence in bounded server memory, never browser state."""
    now = time.monotonic()
    with _EMAIL_FLOW_LOCK:
        for handle, flow in list(_EMAIL_FLOWS.items()):
            if flow.expires_at <= now:
                del _EMAIL_FLOWS[handle]
        if len(_EMAIL_FLOWS) >= _EMAIL_FLOW_LIMIT:
            raise AuthError("Too many pending email requests. Please try again shortly.", code="rate_limited")
        handle, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(64)
        _EMAIL_FLOWS[handle] = _EmailFlow(
            settings.url, settings.redirect_url, email, purpose, verifier, now + EMAIL_FLOW_TTL,
        )
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    # Supabase's PKCE redirect preserves this opaque fragment and adds ?code=.
    # The verifier and purpose never appear in the link or Streamlit widgets.
    target = urlsplit(settings.redirect_url)
    redirect = urlunsplit(target._replace(fragment=urlencode({"auth_flow": handle})))
    return handle, challenge, redirect


def _consume_email_flow(handle, settings):
    with _EMAIL_FLOW_LOCK:
        flow = _EMAIL_FLOWS.pop(handle, None)
    if (flow is None or flow.expires_at <= time.monotonic()
            or flow.project != settings.url or flow.redirect != settings.redirect_url):
        raise AuthError("This email link expired or cannot be verified. Request a new email, or log in if already verified.", code="invalid_callback")
    return flow


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: str
    # Only Supabase-controlled app_metadata may assign a privileged app role.
    role: str = "public"


def load_auth_settings(environ=None, secrets=None) -> AuthSettings:
    """Environment takes precedence; no keys are read from source or user input."""
    env = os.environ if environ is None else environ
    url = env.get("SUPABASE_URL", "")
    key = env.get("SUPABASE_PUBLISHABLE_KEY", "")
    redirect = env.get("SUPABASE_REDIRECT_URL", "")
    if not url or not key or not redirect:
        try:
            source = st.secrets if secrets is None else secrets
            section = source.get("supabase", {})
            url = url or section.get("url", "")
            key = key or section.get("publishable_key", "")
            redirect = redirect or section.get("redirect_url", "")
        except (StreamlitSecretNotFoundError, OSError, ValueError, TypeError, AttributeError):
            if not url or not key:
                raise AuthConfigurationError("Authentication is not configured. Ask the app owner to configure Supabase.") from None
    if not isinstance(url, str) or not isinstance(key, str) or not url or not key:
        raise AuthConfigurationError("Authentication is not configured. Ask the app owner to configure Supabase.")
    url, key = url.strip().rstrip("/"), key.strip()
    try:
        parsed = urlsplit(url)
        valid_url = (parsed.scheme == "https" and parsed.hostname and not parsed.username
                     and not parsed.password and not parsed.path and not parsed.query
                     and not parsed.fragment and parsed.port in (None, 443))
    except ValueError:
        valid_url = False
    if not valid_url:
        raise AuthConfigurationError("The app owner must configure a valid HTTPS Supabase project URL.")
    # Modern publishable keys and legacy anon keys are supported. Never use an
    # administrative secret/service_role key, even though this code runs server-side.
    valid_key = key.startswith("sb_publishable_") and len(key) > len("sb_publishable_")
    if key.count(".") == 2:
        try:
            part = key.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
            valid_key = claims.get("role") == "anon"
        except (ValueError, TypeError, AttributeError):
            valid_key = False
    if not valid_key or any(char.isspace() for char in key):
        raise AuthConfigurationError("Use a Supabase publishable key (or legacy anon key), never a secret or service-role key.")
    redirect = redirect or DEFAULT_REDIRECT_URL
    try:
        target = urlsplit(redirect)
        valid_redirect = (isinstance(redirect, str) and not any(char.isspace() for char in redirect)
                          and target.hostname and not target.username and not target.password
                          and not target.query and not target.fragment
                          and (target.port is None or target.port > 0)
                          and (target.scheme == "https" or (target.scheme == "http"
                               and target.hostname in ("127.0.0.1", "localhost", "::1"))))
    except (ValueError, TypeError, AttributeError):
        valid_redirect = False
    if not valid_redirect:
        raise AuthConfigurationError("Configure an HTTPS app redirect URL, or an HTTP loopback URL for local use, without credentials, query parameters, or fragments.")
    return AuthSettings(url, key, redirect)


def _email(value: str) -> str:
    if not isinstance(value, str) or len(value) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value.strip()):
        raise AuthError("Enter a valid email address.", code="invalid_input")
    return value.strip().lower()


def validate_new_password(password: str, confirmation: str) -> None:
    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise AuthError("Use a password between 12 and 128 characters.", code="invalid_input")
    if password != confirmation:
        raise AuthError("The passwords do not match.", code="invalid_input")


def _code(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{6,10}", value.strip()):
        raise AuthError("Enter the verification code from your email.", code="invalid_input")
    return value.strip()


class SupabaseAuth:
    """Small client for Supabase's documented Auth endpoints, using installed requests."""

    def __init__(self, settings: AuthSettings):
        self.settings = settings

    def _request(self, method, path, *, body=None, token=None, params=None):
        headers = {"apikey": self.settings.publishable_key, "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = requests.request(
                method, f"{self.settings.url}/auth/v1/{path}", headers=headers,
                json=body, params=params, timeout=(5, 15), allow_redirects=False, verify=True,
            )
        except requests.RequestException:
            raise AuthError("The authentication service is unavailable. Please try again shortly.", code="unavailable") from None
        try:
            payload = {} if response.status_code == 204 else response.json()
        except ValueError:
            payload = {}
        if not 200 <= response.status_code < 300:
            code = payload.get("error_code", payload.get("code", "auth_error")) if isinstance(payload, dict) else "auth_error"
            if not isinstance(code, str):
                code = "auth_error"
            messages = {
                "invalid_credentials": "Email or password is incorrect.",
                "email_not_confirmed": "Verify your email before logging in.",
                "otp_expired": "This verification code is invalid or expired. Request a new code.",
                "weak_password": "Choose a stronger password that meets the provider's password policy.",
                "signup_disabled": "Public registration is currently unavailable. Contact the app owner.",
                "email_address_not_authorized": "Email delivery needs configuration by the app owner.",
            }
            if response.status_code == 429:
                raise AuthError("Too many attempts. Wait before trying again.", code="rate_limited")
            if response.status_code >= 500:
                raise AuthError("The authentication service is unavailable. Please try again shortly.", code="unavailable")
            raise AuthError(messages.get(code, "Authentication could not be completed. Check your details or try again later."), code=str(code))
        if not isinstance(payload, dict):
            raise AuthError("The authentication service returned an invalid response.", code="invalid_response")
        return payload

    def _require_email_confirmation(self, *, signup=False):
        settings = self._request("GET", "settings")
        if settings.get("mailer_autoconfirm") is not False:
            raise AuthConfigurationError("Email verification must be enabled in Supabase before authentication can proceed.")
        external = settings.get("external")
        if signup and (settings.get("disable_signup") is True or not isinstance(external, dict)
                       or external.get("email") is not True):
            raise AuthConfigurationError("The app owner must enable public email registration in Supabase.")

    def get_user(self, token: str, *, dashboard=False, expected_method=None, expected_email=None) -> AuthenticatedUser:
        """Validate the exact JWT remotely before inspecting its signed purpose."""
        user = self._request("GET", "user", token=token)
        try:
            user_id = str(UUID(user["id"]))
            email = _email(user["email"])
            confirmed = datetime.fromisoformat(user["email_confirmed_at"].replace("Z", "+00:00"))
            if confirmed.tzinfo is None or user.get("is_anonymous", False) or user.get("role") != "authenticated" or user.get("deleted_at"):
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError):
            raise AuthError("A verified email account is required. Please verify your email and log in.", code="unverified") from None
        if user.get("banned_until"):
            try:
                if datetime.fromisoformat(user["banned_until"].replace("Z", "+00:00")) > datetime.now(timezone.utc):
                    raise AuthError("This account cannot access the dashboard.", code="forbidden")
            except (ValueError, TypeError):
                raise AuthError("This account cannot access the dashboard.", code="forbidden") from None
        if expected_email is not None and email != expected_email:
            raise AuthError("The email link could not establish a matching account session. Please log in again.", code="invalid_session")
        if dashboard or expected_method is not None:
            # /user has already authenticated THIS bearer token over TLS. An
            # unverified decode, user_metadata, or URL type never authorizes it.
            methods = self._validated_methods(token, user_id)
            if (expected_method is not None and expected_method not in methods
                    or dashboard and (methods & {"recovery", "otp", "magiclink"}
                                      or not methods & {"password", "email/signup"})):
                raise AuthError("This session cannot open the dashboard. Complete password recovery or log in again.", code="invalid_session")
        metadata = user.get("app_metadata")
        role = metadata.get("career_role") if isinstance(metadata, dict) else None
        return AuthenticatedUser(user_id, email, role if role in ("evaluator", "admin") else "public")

    def _validated_methods(self, token, user_id):
        """Read claims only after /user validates the exact token's signature."""
        try:
            parts = token.split(".")
            if len(parts) != 3 or not all(parts) or len(token) > 16384:
                raise ValueError
            part = parts[1]
            claims = json.loads(base64.b64decode(part + "=" * (-len(part) % 4), altchars=b"-_", validate=True))
            amr = claims["amr"]
            if (claims.get("sub") != user_id or claims.get("iss") != f"{self.settings.url}/auth/v1"
                    or claims.get("role") != "authenticated"
                    or not isinstance(amr, list) or not amr
                    or not all(isinstance(entry, dict) and isinstance(entry.get("method"), str)
                               and entry["method"] for entry in amr)):
                raise ValueError
            return {entry["method"] for entry in amr}
        except (ValueError, TypeError, KeyError, AttributeError):
            raise AuthError("The session's authentication purpose could not be verified. Please log in or request a new email.", code="invalid_session") from None

    def _session(self, payload, *, purpose="dashboard", expected_method=None, expected_email=None) -> AuthSession:
        try:
            access, refresh = payload["access_token"], payload["refresh_token"]
            lifetime = payload["expires_in"]
            if (not isinstance(access, str) or not access or not isinstance(refresh, str)
                    or not refresh or isinstance(lifetime, bool) or not isinstance(lifetime, (int, float))
                    or not math.isfinite(lifetime) or not 0 < lifetime <= 86400
                    or payload.get("token_type", "").lower() != "bearer"):
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            raise AuthError("A secure session could not be established. Please log in again.", code="invalid_session") from None
        if any(char in access + refresh for char in ("\r", "\n")):
            raise AuthError("A secure session could not be established. Please log in again.", code="invalid_session")
        self.get_user(access, dashboard=purpose == "dashboard",
                      expected_method=expected_method, expected_email=expected_email)
        now = time.time()
        return AuthSession(access, refresh, now + lifetime, now, purpose)

    def complete_email_link(self, payload) -> AuthSession:
        """Exchange a one-use PKCE code bound to server-owned request evidence."""
        if not isinstance(payload, dict):
            raise AuthError("This email link is invalid. Request a new email.", code="invalid_callback")
        if payload.get("error"):
            raise AuthError("This email link is invalid or expired. Request a new email, or log in if already verified.", code="invalid_callback")
        code, handle = payload.get("code"), payload.get("auth_flow")
        if (not isinstance(code, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{16,256}", code)
                or not isinstance(handle, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", handle)
                or any(payload.get(name) is not None for name in ("access_token", "refresh_token", "token_hash"))):
            raise AuthError("This email link cannot be verified safely. Request a new email, or log in if already verified.", code="invalid_callback")
        flow = _consume_email_flow(handle, self.settings)
        self._require_email_confirmation()
        return self._session(
            self._request("POST", "token", params={"grant_type": "pkce"},
                          body={"auth_code": code, "code_verifier": flow.verifier}),
            purpose="recovery" if flow.purpose == "recovery" else "dashboard",
            expected_method="recovery" if flow.purpose == "recovery" else "email/signup",
            expected_email=flow.email,
        )

    def _request_email(self, path, body, purpose):
        handle, challenge, redirect = _email_flow(self.settings, body["email"], purpose)
        try:
            return self._request("POST", path, body={**body, "code_challenge": challenge,
                                                      "code_challenge_method": "s256"},
                                 params={"redirect_to": redirect})
        except AuthError:
            with _EMAIL_FLOW_LOCK:
                _EMAIL_FLOWS.pop(handle, None)
            raise

    def sign_up(self, email, password, confirmation):
        email = _email(email)
        validate_new_password(password, confirmation)
        self._require_email_confirmation(signup=True)
        # Deliberately no user_metadata, app_metadata, role, or admin endpoint.
        self._request_email("signup", {"email": email, "password": password}, "signup")
        # Never authenticate from a sign-up response, including auto-confirm responses.

    def sign_in(self, email, password) -> AuthSession:
        email = _email(email)
        if not isinstance(password, str) or not password or len(password) > 1024:
            raise AuthError("Enter your email and password.", code="invalid_input")
        self._require_email_confirmation()
        return self._session(self._request("POST", "token", params={"grant_type": "password"},
                                           body={"email": email, "password": password}),
                             expected_method="password")

    def refresh(self, session: AuthSession) -> AuthSession:
        return self._session(self._request("POST", "token", params={"grant_type": "refresh_token"},
                                           body={"refresh_token": session.refresh_token}), purpose=session.purpose)

    def resend_verification(self, email):
        self._require_email_confirmation(signup=True)
        self._request_email("resend", {"type": "signup", "email": _email(email)}, "signup")

    def verify_email(self, email, code):
        self._require_email_confirmation()
        session = self._session(self._request("POST", "verify", body={"email": _email(email), "token": _code(code), "type": "email"}), purpose="verification")
        # Email confirmation finishes at Login; the temporary OTP session is revoked.
        try:
            self.sign_out(session)
        except AuthError:
            return False
        return True

    def request_recovery(self, email):
        self._require_email_confirmation()
        try:
            self._request_email("recover", {"email": _email(email)}, "recovery")
        except AuthError as error:
            if error.code not in ("user_not_found", "email_not_found"):
                raise

    def verify_recovery(self, email, code) -> AuthSession:
        self._require_email_confirmation()
        return self._session(self._request("POST", "verify", body={"email": _email(email), "token": _code(code), "type": "recovery"}), purpose="recovery")

    def reset_password(self, session, password, confirmation):
        validate_new_password(password, confirmation)
        if not isinstance(session, AuthSession) or session.purpose != "recovery" or time.time() >= min(session.expires_at, session.created_at + 600):
            raise AuthError("Password recovery expired. Request another recovery code.", code="expired")
        self.get_user(session.access_token)
        self._request("PUT", "user", token=session.access_token, body={"password": password})
        try:
            self.sign_out(session, scope="global")
        except AuthError:
            # The password was already changed. The UI must still discard its
            # recovery session instead of retaining tokens on a logout failure.
            return False
        return True

    def sign_out(self, session, *, scope="local"):
        self._request("POST", "logout", token=session.access_token, params={"scope": scope})


def clear_authentication(state):
    """Discard visitor state without touching shared data caches or other visitors."""
    state.clear()


def accept_email_link(payload, state=None):
    """Consume a one-shot handoff; recovery never becomes dashboard login."""
    state = st.session_state if state is None else state
    clear_authentication(state)
    try:
        session = SupabaseAuth(load_auth_settings()).complete_email_link(payload)
    except AuthError as error:
        state[NOTICE_KEY] = str(error)
        return
    if session.purpose == "recovery":
        state[RECOVERY_KEY] = session
        state["auth_mode"] = "Forgot Password"
        state[NOTICE_KEY] = "Recovery link verified. Choose a new password, then log in again."
    elif session.purpose == "dashboard":
        state[SESSION_KEY] = session


def get_authenticated_user(state=None) -> AuthenticatedUser | None:
    state = st.session_state if state is None else state
    session = state.get(SESSION_KEY)
    if not isinstance(session, AuthSession) or session.purpose != "dashboard":
        return None
    try:
        client = SupabaseAuth(load_auth_settings())
        if time.time() >= session.expires_at - 30:
            session = client.refresh(session)
            state[SESSION_KEY] = session
        return client.get_user(session.access_token, dashboard=True)
    except AuthError:
        clear_authentication(state)
        state[NOTICE_KEY] = "Your session could not be verified. Please log in again."
        return None


def require_authenticated_user() -> AuthenticatedUser:
    """Defense at the shared page boundary, including direct page execution."""
    user = get_authenticated_user()
    if user is None:
        st.info("Please log in with a verified email account to access the dashboard.")
        st.stop()
    return user


def logout(state=None):
    state = st.session_state if state is None else state
    session = state.get(SESSION_KEY)
    try:
        if isinstance(session, AuthSession):
            SupabaseAuth(load_auth_settings()).sign_out(session)
    except AuthError:
        notice = "Logged out locally. The service could not confirm session revocation; avoid reusing this browser session."
    else:
        notice = "You have been logged out."
    finally:
        clear_authentication(state)
    state[NOTICE_KEY] = notice
