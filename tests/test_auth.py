"""Auth transport, fail-closed access, and native UI tests; no real accounts created.

Requests Session.request is mocked, unknown routes fail, and adapter sends are
blocked. The gate, token handling, forms, navigation, and existing dashboard run
in-process in AppTest; no Streamlit server or real Auth service is started.
"""

import base64
from dataclasses import replace
import hashlib
import json
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import requests
from streamlit.components.v2.bidi_component.main import _make_trigger_id
from streamlit.proto.TextInput_pb2 import TextInput as TextInputProto
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.runtime.scriptrunner import StopException
from streamlit.testing.v1 import AppTest

from src.auth_support import (
    AuthConfigurationError, AuthError, AuthSession, AuthSettings, AuthenticatedUser,
    DEFAULT_REDIRECT_URL, NOTICE_KEY, RECOVERY_KEY, SESSION_KEY, SupabaseAuth,
    accept_email_link, get_authenticated_user,
    load_auth_settings, logout, require_authenticated_user, validate_new_password,
)
from src.auth_ui import EMAIL_LINK_KEY
from test_dashboard import NavigationAppTest, PAGES, ROOT


PROJECT = "https://auth.example.test"
KEY = "sb_publishable_test_only_not_a_real_credential"
EMAIL = "test-user@example.test"
PASSWORD = "A-test-password-1234"
USER_ID = "a21f595c-93b9-471b-99c8-5a9ad88721cb"


def access_token(method="password", **changes):
    # The HTTP /user fixture represents signature validation by Supabase.
    claims = {"sub": USER_ID, "iss": f"{PROJECT}/auth/v1", "role": "authenticated",
              "amr": [{"method": method, "timestamp": int(time.time())}], **changes}
    encoded = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"test-header.{encoded}.test-signature"


ACCESS = access_token()


def user(**changes):
    return {"id": USER_ID, "email": EMAIL, "role": "authenticated", "is_anonymous": False,
            "email_confirmed_at": "2026-01-01T00:00:00Z", "app_metadata": {}, **changes}


def token_response(**changes):
    return {"access_token": ACCESS, "refresh_token": "unit-test-refresh",
            "expires_in": 3600, "token_type": "bearer", "user": user(), **changes}


def session(**changes):
    now = time.time()
    return replace(AuthSession(ACCESS, "unit-test-refresh", now + 3600, now), **changes)


def email_link(**changes):
    return {"access_token": "unit-test-access", "refresh_token": "unit-test-refresh",
            "token_type": "bearer", "type": "signup", **changes}


class Response:
    def __init__(self, status, payload):
        self.status_code, self.payload = status, payload

    def json(self):
        return self.payload


class AuthFlowAppTest(NavigationAppTest):
    authenticated = False


class OfflineAuthTestCase(unittest.TestCase):
    """Keep all authentication cases behind HTTP-client mocks and a send guard."""

    def setUp(self):
        self.flow_patch = patch.dict("src.auth_support._EMAIL_FLOWS", clear=True)
        self.flow_patch.start()
        self.addCleanup(self.flow_patch.stop)
        self.pkce_codes = {}
        self.last_code = None
        self.http_patch = patch(
            "requests.sessions.Session.request", autospec=True,
            side_effect=AssertionError("No HTTP response fixture was configured."),
        )
        self.request = self.http_patch.start()
        self.addCleanup(self.http_patch.stop)
        self.send_patch = patch(
            "requests.adapters.HTTPAdapter.send", autospec=True,
            side_effect=AssertionError("Network sends are forbidden in authentication tests."),
        )
        self.network_send = self.send_patch.start()
        self.addCleanup(self.send_patch.stop)
        self.addCleanup(self.network_send.assert_not_called)

    def email_response(self, path, options):
        body = options["json"]
        self.last_code = f"test-authorization-code-{len(self.pkce_codes) + 1}"
        self.pkce_codes[self.last_code] = (body["code_challenge"],
                                           "recovery" if path == "recover" else "email/signup")
        return Response(200, {})

    def exchange_response(self, options):
        body = options["json"]
        expected = self.pkce_codes.pop(body["auth_code"], None)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(body["code_verifier"].encode()).digest()).decode().rstrip("=")
        if expected is None or expected[0] != challenge:
            return Response(400, {"error_code": "bad_code_verifier"})
        return Response(200, token_response(access_token=access_token(expected[1])))

    def pkce_link(self, purpose="signup", **changes):
        client = SupabaseAuth(AuthSettings(PROJECT, KEY))
        if purpose == "recovery":
            client.request_recovery(EMAIL)
        else:
            client.resend_verification(EMAIL)
        redirect = self.request.call_args.kwargs["params"]["redirect_to"]
        handle = parse_qs(urlsplit(redirect).fragment)["auth_flow"][0]
        if hasattr(self, "requests"):
            self.requests.clear()
        return {"code": self.last_code, "auth_flow": handle, **changes}

    def auth_path(self, method, url):
        prefix = f"{PROJECT}/auth/v1/"
        self.assertTrue(url.startswith(prefix), "Unexpected HTTP host or path.")
        path = url.removeprefix(prefix)
        self.assertIn((method.upper(), path), {
            ("GET", "settings"), ("GET", "user"), ("PUT", "user"),
            ("POST", "signup"), ("POST", "token"), ("POST", "verify"),
            ("POST", "resend"), ("POST", "recover"), ("POST", "logout"),
        }, "Unexpected Auth endpoint or method.")
        return path


class SupabaseTransportTests(OfflineAuthTestCase):
    def setUp(self):
        super().setUp()
        self.client = SupabaseAuth(AuthSettings(PROJECT, KEY))
        self.requests = []
        self.responses = {}
        self.settings = {"mailer_autoconfirm": False, "disable_signup": False, "external": {"email": True}}
        self.request.side_effect = self.provider

    def provider(self, http_session, method, url, **kwargs):
        path = self.auth_path(method, url)
        self.requests.append((method, path, kwargs))
        if (method, path) in self.responses:
            configured = self.responses[method, path]
            if isinstance(configured, list):
                self.assertTrue(configured, "The HTTP response fixture was exhausted.")
                configured = configured.pop(0)
            if isinstance(configured, Exception):
                raise configured
            return configured
        if path == "settings":
            return Response(200, self.settings)
        if path in ("signup", "resend", "recover"):
            return self.email_response(path, kwargs)
        if path == "token" and kwargs.get("params") == {"grant_type": "pkce"}:
            return self.exchange_response(kwargs)
        if path in ("token", "verify"):
            return Response(200, token_response())
        if path == "user":
            return Response(200, user())
        return Response(204 if path == "logout" else 200, {})

    def test_signup_sends_email_password_and_pkce_only_and_never_creates_login_session(self):
        self.assertIsNone(self.client.sign_up(EMAIL.upper(), PASSWORD, PASSWORD))
        _, path, options = self.requests[-1]
        self.assertEqual(path, "signup")
        self.assertEqual(set(options["json"]), {"email", "password", "code_challenge", "code_challenge_method"})
        self.assertEqual(options["json"]["email"], EMAIL)
        self.assertEqual(options["json"]["password"], PASSWORD)
        self.assertEqual(options["json"]["code_challenge_method"], "s256")
        self.assertEqual(options["params"]["redirect_to"].split("#")[0], DEFAULT_REDIRECT_URL)
        self.assertNotIn("Authorization", options["headers"])

    def test_signup_rejects_auto_confirmation_before_account_creation(self):
        self.settings["mailer_autoconfirm"] = True
        with self.assertRaises(AuthConfigurationError):
            self.client.sign_up(EMAIL, PASSWORD, PASSWORD)
        self.assertEqual([path for _, path, _ in self.requests], ["settings"])

    def test_signup_requires_explicit_enabled_email_and_public_registration(self):
        for setting in ({"disable_signup": True}, {"external": {"email": False}}, {"mailer_autoconfirm": None}):
            with self.subTest(setting=setting):
                self.settings.update(setting)
                with self.assertRaises(AuthConfigurationError):
                    self.client.sign_up(EMAIL, PASSWORD, PASSWORD)

    def test_login_requires_provider_verified_user_not_token_response_claims(self):
        self.responses["POST", "token"] = Response(200, token_response(user=user(email_confirmed_at=None)))
        result = self.client.sign_in(EMAIL, PASSWORD)
        self.assertIsInstance(result, AuthSession)
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])
        self.assertEqual(self.requests[1][2]["params"], {"grant_type": "password"})
        self.assertEqual(self.requests[-1][2]["headers"]["Authorization"], f"Bearer {ACCESS}")

    def test_login_rejects_unverified_provider_user_even_if_response_claims_verified(self):
        self.responses["GET", "user"] = Response(200, user(email_confirmed_at=None))
        with self.assertRaisesRegex(AuthError, "verified email"):
            self.client.sign_in(EMAIL, PASSWORD)

    def test_anonymous_deleted_banned_and_invalid_users_are_denied(self):
        cases = ({"is_anonymous": True}, {"deleted_at": "2026-01-01"},
                 {"banned_until": "2999-01-01T00:00:00Z"}, {"role": "service_role"},
                 {"id": "not-a-user-id"}, {"email_confirmed_at": "invalid"}, {"email": ""})
        for changes in cases:
            with self.subTest(changes=changes):
                self.responses["GET", "user"] = Response(200, user(**changes))
                with self.assertRaises(AuthError):
                    self.client.get_user("unit-test-access")

    def test_public_account_cannot_self_assign_evaluator_or_admin_role(self):
        for role in ("admin", "evaluator"):
            with self.subTest(role=role):
                self.responses["GET", "user"] = Response(200, user(user_metadata={"career_role": role, "is_admin": True}))
                self.assertEqual(self.client.get_user("unit-test-access").role, "public")

    def test_privileged_roles_require_server_controlled_app_metadata(self):
        for role in ("admin", "evaluator"):
            with self.subTest(role=role):
                self.responses["GET", "user"] = Response(200, user(app_metadata={"career_role": role}))
                self.assertEqual(self.client.get_user("unit-test-access").role, role)

    def test_unknown_or_malformed_role_metadata_gives_no_elevated_role(self):
        for metadata in (None, "admin", {"career_role": "owner"}):
            self.responses["GET", "user"] = Response(200, user(app_metadata=metadata))
            self.assertEqual(self.client.get_user("unit-test-access").role, "public")

    def test_network_transport_uses_tls_timeout_no_redirect_and_no_url_tokens(self):
        self.client.sign_in(EMAIL, PASSWORD)
        for _, path, options in self.requests:
            self.assertEqual(options["timeout"], (5, 15))
            self.assertTrue(options["verify"])
            self.assertFalse(options["allow_redirects"])
            self.assertEqual(options["headers"]["apikey"], KEY)
            self.assertNotIn("unit-test-access", path)
            self.assertNotIn(PASSWORD, path)

    def test_network_failures_never_expose_provider_exception_or_credentials(self):
        self.responses["GET", "user"] = requests.ConnectionError(f"private {KEY} {PASSWORD}")
        with self.assertRaises(AuthError) as caught:
            self.client.get_user("unit-test-access")
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(PASSWORD, str(caught.exception))
        self.assertEqual(caught.exception.code, "unavailable")

    def test_error_payloads_are_sanitized_and_rate_limits_are_handled(self):
        for status in (400, 401, 403, 429, 500, 302):
            with self.subTest(status=status):
                self.responses["GET", "user"] = Response(status, {"msg": f"private {KEY} {PASSWORD}"})
                with self.assertRaises(AuthError) as caught:
                    self.client.get_user("unit-test-access")
                self.assertNotIn(KEY, str(caught.exception))
                self.assertNotIn(PASSWORD, str(caught.exception))
                if status == 429:
                    self.assertEqual(caught.exception.code, "rate_limited")

    def test_invalid_provider_json_and_session_responses_are_denied(self):
        for payload in ([], None, {}, token_response(expires_in=float("nan")),
                        token_response(expires_in=True), token_response(refresh_token=""),
                        token_response(token_type="other")):
            with self.subTest(payload=payload):
                self.responses["POST", "token"] = Response(200, payload)
                with self.assertRaises(AuthError):
                    self.client.sign_in(EMAIL, PASSWORD)

    def test_email_verification_validates_token_then_revokes_temporary_session(self):
        self.client.verify_email(EMAIL, "123456")
        verify = next(options for _, path, options in self.requests if path == "verify")
        self.assertEqual(verify["json"], {"email": EMAIL, "token": "123456", "type": "email"})
        self.assertEqual(self.requests[-1][1], "logout")

    def test_resend_uses_signup_type_and_does_not_return_login(self):
        self.assertIsNone(self.client.resend_verification(EMAIL))
        self.assertEqual(self.requests[-1][2]["json"]["email"], EMAIL)
        self.assertEqual(self.requests[-1][2]["json"]["type"], "signup")
        self.assertEqual(self.requests[-1][2]["json"]["code_challenge_method"], "s256")
        self.assertTrue(self.requests[-1][2]["params"]["redirect_to"].startswith(DEFAULT_REDIRECT_URL + "#auth_flow="))

    def test_recovery_request_keeps_unknown_address_response_generic(self):
        self.responses["POST", "recover"] = Response(400, {"error_code": "user_not_found"})
        self.assertIsNone(self.client.request_recovery(EMAIL))
        self.assertEqual(self.requests[-1][1], "recover")
        self.assertTrue(self.requests[-1][2]["params"]["redirect_to"].startswith(DEFAULT_REDIRECT_URL + "#auth_flow="))

    def test_confirmation_link_exchanges_bound_code_with_provider_expiry(self):
        payload = self.pkce_link(expires_in=999999999, type="recovery")
        issued = access_token("email/signup")
        self.responses["POST", "token"] = Response(200, token_response(
            access_token=issued, refresh_token="rotated-refresh", expires_in=1200,
        ))
        before = time.time()
        result = self.client.complete_email_link(payload)
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])
        self.assertEqual(result.access_token, issued)
        self.assertEqual(result.purpose, "dashboard")
        self.assertEqual(result.refresh_token, "rotated-refresh")
        self.assertAlmostEqual(result.expires_at - result.created_at, 1200)
        self.assertGreaterEqual(result.created_at, before)
        self.assertEqual(self.requests[1][2]["params"], {"grant_type": "pkce"})
        self.assertEqual(self.requests[1][2]["json"]["auth_code"], payload["code"])
        self.assertEqual(self.requests[2][2]["headers"]["Authorization"], f"Bearer {issued}")

    def test_malformed_confirmation_links_cannot_contact_provider(self):
        for payload in (None, [], {}, email_link(error="otp_expired"),
                        email_link(type="invite"), email_link(type=None),
                        email_link(token_type="other"), email_link(access_token=None),
                        email_link(refresh_token=""), email_link(access_token="bad\r\nvalue"),
                        email_link(refresh_token="x" * 16385)):
            with self.subTest(kind=type(payload).__name__), self.assertRaises(AuthError):
                self.client.complete_email_link(payload)
        self.assertEqual(self.requests, [])

    def test_confirmation_link_error_text_is_sanitized(self):
        with self.assertRaises(AuthError) as caught:
            self.client.complete_email_link(email_link(error=f"{KEY} {PASSWORD}"))
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(PASSWORD, str(caught.exception))

    def test_confirmation_link_rejects_unverified_accounts_before_refresh(self):
        payload = self.pkce_link()
        self.responses["GET", "user"] = Response(200, user(email_confirmed_at=None))
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])

    def test_confirmation_link_rejects_invalid_or_outage_provider(self):
        for response in (Response(401, {}), requests.ConnectionError("unavailable")):
            payload = self.pkce_link()
            self.responses["GET", "user"] = response
            with self.assertRaises(AuthError):
                self.client.complete_email_link(payload)

    def test_confirmation_link_rejects_failed_refresh(self):
        payload = self.pkce_link()
        self.responses["POST", "token"] = Response(400, {"error_code": "refresh_token_not_found"})
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)

    def test_confirmation_link_rejects_tokens_from_different_users(self):
        payload = self.pkce_link()
        self.responses["GET", "user"] = Response(200, user(id="a66f290c-e4df-4604-b419-a9e7bccf87f4", email="other@example.test"))
        with self.assertRaisesRegex(AuthError, "matching account"):
            self.client.complete_email_link(payload)
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])

    def test_confirmation_link_requires_provider_email_confirmation_setting(self):
        payload = self.pkce_link()
        self.settings["mailer_autoconfirm"] = True
        with self.assertRaises(AuthConfigurationError):
            self.client.complete_email_link(payload)
        self.assertEqual([path for _, path, _ in self.requests], ["settings"])

    def test_confirmation_link_checks_verified_email_after_code_exchange(self):
        payload = self.pkce_link()
        self.responses["GET", "user"] = Response(200, user(email_confirmed_at=None))
        with self.assertRaisesRegex(AuthError, "verified email"):
            self.client.complete_email_link(payload)
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])

    def test_confirmation_link_establishes_session_through_http_mock_only(self):
        payload = self.pkce_link()
        state = {RECOVERY_KEY: session(), EMAIL_LINK_KEY: {"callback": email_link()}}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            accept_email_link(payload, state)
            self.assertEqual(set(state), {SESSION_KEY})
            self.assertIsInstance(state[SESSION_KEY], AuthSession)
            self.assertEqual(get_authenticated_user(state), AuthenticatedUser(USER_ID, EMAIL))
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user", "user"])

    def test_confirmation_link_failed_refresh_clears_old_session(self):
        payload = self.pkce_link()
        self.responses["POST", "token"] = Response(400, {"error_code": "refresh_token_not_found"})
        state = {SESSION_KEY: session(), RECOVERY_KEY: session(), EMAIL_LINK_KEY: {"callback": email_link()}}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            accept_email_link(payload, state)
        self.assertEqual(set(state), {NOTICE_KEY})
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token"])

    def test_recovery_link_remains_separate_with_real_auth_client(self):
        payload = self.pkce_link("recovery")
        state = {SESSION_KEY: session()}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            accept_email_link(payload, state)
            self.assertIsNone(get_authenticated_user(state))
        self.assertNotIn(SESSION_KEY, state)
        self.assertIsInstance(state[RECOVERY_KEY], AuthSession)
        self.assertEqual(state["auth_mode"], "Forgot Password")
        self.assertEqual([path for _, path, _ in self.requests], ["settings", "token", "user"])

    def test_recovery_tokens_relabelled_as_signup_cannot_authorize_dashboard(self):
        # Implicit recovery tokens have the same generic OTP identity evidence
        # as signup tokens. A browser-controlled label cannot distinguish them.
        state = {}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            accept_email_link(email_link(type="signup"), state)
            self.assertIsNone(get_authenticated_user(state))
        self.assertNotIn(SESSION_KEY, state)
        self.assertEqual(self.requests, [])

    def test_pkce_recovery_relabelled_as_signup_stays_recovery_only(self):
        payload = {**self.pkce_link("recovery", type="signup"), "purpose": "dashboard"}
        state = {SESSION_KEY: session()}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            accept_email_link(payload, state)
            self.assertIsNone(get_authenticated_user(state))
        self.assertNotIn(SESSION_KEY, state)
        self.assertEqual(state[RECOVERY_KEY].purpose, "recovery")
        self.assertEqual(state["auth_mode"], "Forgot Password")
        self.client.reset_password(state[RECOVERY_KEY], PASSWORD, PASSWORD)
        self.assertIn(("PUT", "user"), [(method, path) for method, path, _ in self.requests])

    def test_callback_type_can_be_missing_or_changed_without_changing_server_purpose(self):
        for purpose, hint in (("signup", None), ("signup", "recovery"),
                              ("recovery", None), ("recovery", "signup")):
            with self.subTest(purpose=purpose, hint=hint):
                result = self.client.complete_email_link(self.pkce_link(purpose, type=hint))
                self.assertEqual(result.purpose, "recovery" if purpose == "recovery" else "dashboard")

    def test_recovery_code_with_signup_flow_handle_fails_pkce_exchange(self):
        recovery, signup = self.pkce_link("recovery"), self.pkce_link()
        payload = {**recovery, "auth_flow": signup["auth_flow"], "type": "signup"}
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)
        self.assertNotIn("user", [path for _, path, _ in self.requests])

    def test_signup_flow_rejects_recovery_or_ambiguous_method_from_provider(self):
        for method in ("recovery", "otp", "magiclink", "password"):
            with self.subTest(method=method):
                payload = self.pkce_link(type="signup")
                self.responses["POST", "token"] = Response(200, token_response(access_token=access_token(method)))
                with self.assertRaises(AuthError):
                    self.client.complete_email_link(payload)

    def test_recovery_flow_requires_provider_recovery_method(self):
        for method in ("email/signup", "otp", "password"):
            with self.subTest(method=method):
                payload = self.pkce_link("recovery", type="signup")
                self.responses["POST", "token"] = Response(200, token_response(access_token=access_token(method)))
                with self.assertRaises(AuthError):
                    self.client.complete_email_link(payload)

    def test_email_code_and_handle_can_only_be_consumed_once(self):
        payload = self.pkce_link()
        self.client.complete_email_link(payload)
        count = len(self.requests)
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)
        self.assertEqual(len(self.requests), count)

    def test_failed_exchange_also_consumes_pending_flow(self):
        payload = self.pkce_link()
        self.responses["POST", "token"] = Response(400, {"error_code": "bad_code_verifier"})
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)
        count = len(self.requests)
        with self.assertRaises(AuthError):
            self.client.complete_email_link(payload)
        self.assertEqual(len(self.requests), count)

    def test_expired_or_missing_flow_never_contacts_provider(self):
        from src.auth_support import EMAIL_FLOW_TTL
        payload = self.pkce_link()
        with patch("src.auth_support.time.monotonic", return_value=time.monotonic() + EMAIL_FLOW_TTL + 1):
            with self.assertRaises(AuthError):
                self.client.complete_email_link(payload)
        with self.assertRaises(AuthError):
            self.client.complete_email_link({**payload, "auth_flow": "x" * 43})
        self.assertEqual(self.requests, [])

    def test_flow_cannot_be_used_with_a_different_project_or_redirect(self):
        for changes in ({"url": "https://other.example.test"}, {"redirect_url": "https://app.example.test"}):
            payload = self.pkce_link()
            other = SupabaseAuth(replace(self.client.settings, **changes))
            with self.assertRaises(AuthError):
                other.complete_email_link(payload)
        self.assertEqual(self.requests, [])

    def test_dashboard_gate_denies_recovery_even_if_session_purpose_is_dashboard(self):
        for methods in (["recovery"], ["otp"], ["magiclink"], ["password", "recovery"],
                        ["email/signup", "otp"]):
            with self.subTest(methods=methods):
                token = access_token(amr=[{"method": method} for method in methods])
                state = {SESSION_KEY: session(access_token=token)}
                with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
                    self.assertIsNone(get_authenticated_user(state))
                self.assertNotIn(SESSION_KEY, state)

    def test_refresh_cannot_convert_recovery_token_to_dashboard_session(self):
        self.responses["POST", "token"] = Response(200, token_response(access_token=access_token("recovery")))
        state = {SESSION_KEY: session(expires_at=time.time() - 1)}
        with patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY)):
            self.assertIsNone(get_authenticated_user(state))
        self.assertNotIn(SESSION_KEY, state)

    def test_missing_or_malformed_purpose_claims_fail_closed(self):
        claims = ({"amr": None}, {"amr": []}, {"amr": "password"}, {"amr": [{}]},
                  {"amr": [{"method": None}]}, {"sub": "other"},
                  {"iss": "https://other.example.test/auth/v1"}, {"role": "anon"})
        for changes in claims:
            with self.subTest(changes=changes), self.assertRaises(AuthError):
                self.client.get_user(access_token(**changes), dashboard=True)
        for token in ("opaque-token", "a.!.signature", "a.W10.signature", "a.bnVsbA.signature"):
            with self.subTest(token=token), self.assertRaises(AuthError):
                self.client.get_user(token, dashboard=True)

    def test_edited_jwt_claims_cannot_skip_remote_signature_validation(self):
        self.responses["GET", "user"] = Response(401, {"error_code": "bad_jwt"})
        with self.assertRaises(AuthError):
            self.client.get_user(access_token("email/signup"), dashboard=True)
        self.assertEqual([path for _, path, _ in self.requests], ["user"])

    def test_pkce_verifier_is_not_in_redirect_or_request_object_representations(self):
        from src.auth_support import _EMAIL_FLOWS
        payload = self.pkce_link()
        flow = _EMAIL_FLOWS[payload["auth_flow"]]
        self.assertNotIn(flow.verifier, repr(flow))
        self.assertNotIn(flow.verifier, str(payload))
        self.assertNotIn("recovery", str(payload))

    def test_failed_email_request_discards_pending_flow(self):
        from src.auth_support import _EMAIL_FLOWS
        self.responses["POST", "recover"] = requests.ConnectionError("unavailable")
        with self.assertRaises(AuthError):
            self.client.request_recovery(EMAIL)
        self.assertEqual(_EMAIL_FLOWS, {})

    def test_http_mock_rejects_unknown_hosts_and_routes(self):
        for url in ("https://unexpected.example.test/", f"{PROJECT}/auth/v1/admin/users"):
            with self.subTest(url=url), self.assertRaises(AssertionError):
                requests.get(url)
        self.network_send.assert_not_called()

    def test_recovery_verification_uses_recovery_type(self):
        result = self.client.verify_recovery(EMAIL, "123456")
        self.assertIsInstance(result, AuthSession)
        verify = next(options for _, path, options in self.requests if path == "verify")
        self.assertEqual(verify["json"]["type"], "recovery")

    def test_recovery_password_update_validates_user_and_revokes_all_refresh_sessions(self):
        self.client.reset_password(session(purpose="recovery"), PASSWORD, PASSWORD)
        self.assertEqual([path for _, path, _ in self.requests], ["user", "user", "logout"])
        update = self.requests[1][2]
        self.assertEqual(update["json"], {"password": PASSWORD})
        self.assertEqual(self.requests[-1][2]["params"], {"scope": "global"})

    def test_successful_password_change_stays_successful_if_provider_logout_fails(self):
        self.responses["POST", "logout"] = requests.ConnectionError("unavailable")
        self.assertFalse(self.client.reset_password(session(purpose="recovery"), PASSWORD, PASSWORD))
        self.assertIn(("PUT", "user"), [(method, path) for method, path, _ in self.requests])

    def test_expired_recovery_cannot_change_password(self):
        with self.assertRaises(AuthError):
            self.client.reset_password(session(created_at=time.time() - 601), PASSWORD, PASSWORD)
        self.assertEqual(self.requests, [])

    def test_invalid_email_code_password_and_mismatch_do_not_contact_provider(self):
        for operation in (
            lambda: self.client.sign_up("invalid", PASSWORD, PASSWORD),
            lambda: self.client.sign_up(EMAIL, "short", "short"),
            lambda: self.client.sign_up(EMAIL, PASSWORD, "different"),
            lambda: self.client.sign_in(EMAIL, ""),
        ):
            with self.assertRaises(AuthError):
                operation()
        self.assertEqual(self.requests, [])
        with self.assertRaises(AuthError):
            self.client.verify_email(EMAIL, "invalid")
        self.assertNotIn("verify", [path for _, path, _ in self.requests])


class AuthStateTests(OfflineAuthTestCase):
    def setUp(self):
        super().setUp()
        self.settings_patch = patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY))
        self.client_patch = patch("src.auth_support.SupabaseAuth")
        self.settings_patch.start()
        self.client = self.client_patch.start().return_value
        self.client.get_user.return_value = AuthenticatedUser(USER_ID, EMAIL)
        self.addCleanup(self.client_patch.stop)
        self.addCleanup(self.settings_patch.stop)

    def test_missing_or_fabricated_login_flags_grant_no_access(self):
        for state in ({}, {"logged_in": True, "is_admin": True}, {SESSION_KEY: {"access_token": "fake"}}, {SESSION_KEY: "fake"}):
            with self.subTest(state=state):
                self.assertIsNone(get_authenticated_user(state))
        self.client.get_user.assert_not_called()

    def test_each_protected_request_validates_with_provider(self):
        state = {SESSION_KEY: session()}
        for _ in range(2):
            self.assertEqual(get_authenticated_user(state).user_id, USER_ID)
        self.assertEqual(self.client.get_user.call_count, 2)

    def test_expiring_tokens_rotate_and_are_validated_before_access(self):
        old = session(expires_at=time.time() + 10)
        new = session(access_token="rotated-access", refresh_token="rotated-refresh")
        self.client.refresh.return_value = new
        state = {SESSION_KEY: old}
        self.assertIsNotNone(get_authenticated_user(state))
        self.client.refresh.assert_called_once_with(old)
        self.client.get_user.assert_called_once_with("rotated-access", dashboard=True)
        self.assertIs(state[SESSION_KEY], new)

    def test_provider_outage_or_invalid_token_denies_access_and_clears_user_state(self):
        self.client.get_user.side_effect = AuthError("unavailable", code="unavailable")
        state = {SESSION_KEY: session(), "dashboard_departments": ["Sales"]}
        self.assertIsNone(get_authenticated_user(state))
        self.assertEqual(set(state), {NOTICE_KEY})

    def test_refresh_failure_never_falls_back_to_old_session(self):
        self.client.refresh.side_effect = AuthError("expired")
        state = {SESSION_KEY: session(expires_at=time.time() - 1)}
        self.assertIsNone(get_authenticated_user(state))
        self.assertNotIn(SESSION_KEY, state)
        self.client.get_user.assert_not_called()

    def test_recovery_session_never_authorizes_dashboard(self):
        self.assertIsNone(get_authenticated_user({RECOVERY_KEY: session()}))
        self.assertIsNone(get_authenticated_user({SESSION_KEY: session(purpose="recovery")}))
        self.client.get_user.assert_not_called()

    def test_logout_revokes_only_visitor_session_and_clears_it(self):
        one = {SESSION_KEY: session(), "dashboard_level": 2}
        two = {SESSION_KEY: session(access_token="other-visitor")}
        logout(one)
        self.client.sign_out.assert_called_once()
        self.assertEqual(set(one), {NOTICE_KEY})
        self.assertIn(SESSION_KEY, two)

    def test_logout_removes_local_access_even_if_revocation_fails(self):
        self.client.sign_out.side_effect = AuthError("unavailable")
        state = {SESSION_KEY: session()}
        logout(state)
        self.assertNotIn(SESSION_KEY, state)
        self.assertIn("Logged out locally", state[NOTICE_KEY])

    def test_shared_page_guard_stops_before_any_data_load(self):
        with patch("src.auth_support.get_authenticated_user", return_value=None), patch("src.auth_support.st.info"), patch("src.auth_support.st.stop", side_effect=StopException()):
            with self.assertRaises(StopException):
                require_authenticated_user()

    def test_tokens_and_keys_are_not_in_object_representations(self):
        self.assertNotIn("unit-test-access", repr(session()))
        self.assertNotIn("unit-test-refresh", repr(session()))
        self.assertNotIn(KEY, repr(AuthSettings(PROJECT, KEY)))

    def test_signup_link_establishes_only_validated_session_and_clears_callback(self):
        validated = session()
        self.client.complete_email_link.return_value = validated
        state = {RECOVERY_KEY: session(), EMAIL_LINK_KEY: {"callback": email_link()}, "is_admin": True}
        accept_email_link(email_link(), state)
        self.client.complete_email_link.assert_called_once_with(email_link())
        self.assertEqual(state, {SESSION_KEY: validated})

    def test_recovery_link_establishes_recovery_only_and_clears_previous_login(self):
        validated = session(purpose="recovery")
        self.client.complete_email_link.return_value = validated
        state = {SESSION_KEY: session()}
        accept_email_link(email_link(type="recovery"), state)
        self.assertIs(state[RECOVERY_KEY], validated)
        self.assertNotIn(SESSION_KEY, state)
        self.assertEqual(state["auth_mode"], "Forgot Password")
        self.assertIsNone(get_authenticated_user(state))

    def test_invalid_link_removes_old_authentication_and_keeps_no_tokens(self):
        self.client.complete_email_link.side_effect = AuthError("This email link is invalid.")
        state = {SESSION_KEY: session(), RECOVERY_KEY: session(), EMAIL_LINK_KEY: {"callback": email_link()}}
        accept_email_link(email_link(), state)
        self.assertEqual(set(state), {NOTICE_KEY})

    def test_missing_configuration_cannot_accept_callback(self):
        with patch("src.auth_support.load_auth_settings", side_effect=AuthConfigurationError("Not configured.")):
            state = {}
            accept_email_link(email_link(), state)
        self.assertEqual(state, {NOTICE_KEY: "Not configured."})
        self.client.complete_email_link.assert_not_called()


class AuthConfigurationTests(OfflineAuthTestCase):
    def test_environment_and_secrets_configuration_both_supported(self):
        from_env = load_auth_settings({"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": KEY}, {})
        from_secrets = load_auth_settings({}, {"supabase": {"url": PROJECT, "publishable_key": KEY}})
        self.assertEqual(from_env, from_secrets)

    def test_missing_configuration_fails_closed(self):
        with self.assertRaises(AuthConfigurationError):
            load_auth_settings({}, {})

    def test_insecure_or_credential_bearing_urls_are_rejected(self):
        for url in ("http://example.test", "https://name:password@example.test", "https://example.test/path",
                    "https://example.test?key=secret", "https://example.test#fragment", "https://example.test:bad"):
            with self.subTest(url=url), self.assertRaises(AuthConfigurationError):
                load_auth_settings({"SUPABASE_URL": url, "SUPABASE_PUBLISHABLE_KEY": KEY}, {})

    def test_secret_service_role_and_unknown_keys_are_rejected(self):
        def jwt(role):
            body = base64.urlsafe_b64encode(json.dumps({"role": role}).encode()).decode().rstrip("=")
            return f"test.{body}.signature"
        for key in ("sb_secret_test", jwt("service_role"), "unknown", "sb_publishable_test\nvalue"):
            with self.subTest(key_type=key.split(".")[0]), self.assertRaises(AuthConfigurationError):
                load_auth_settings({"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": key}, {})
        self.assertEqual(load_auth_settings({"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": jwt("anon")}, {}).url, PROJECT)

    def test_new_password_policy_does_not_silently_trim_passwords(self):
        validate_new_password(" with spaces 1234 ", " with spaces 1234 ")
        with self.assertRaises(AuthError):
            validate_new_password(" with spaces 1234 ", "with spaces 1234")

    def test_local_confirmation_redirect_is_default_and_has_no_secrets(self):
        settings = load_auth_settings({"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": KEY}, {})
        self.assertEqual(settings.redirect_url, "http://127.0.0.1:8501")

    def test_redirect_can_be_configured_by_environment_or_secrets(self):
        redirect = "https://career.example.test"
        settings = load_auth_settings(
            {"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": KEY, "SUPABASE_REDIRECT_URL": redirect},
            {"supabase": {"redirect_url": "https://other.example.test"}},
        )
        self.assertEqual(settings.redirect_url, redirect)
        settings = load_auth_settings({}, {"supabase": {"url": PROJECT, "publishable_key": KEY, "redirect_url": redirect}})
        self.assertEqual(settings.redirect_url, redirect)

    def test_redirect_rejects_external_http_credentials_query_and_fragment(self):
        for redirect in ("http://example.test", "https://name:password@example.test", "javascript:alert(1)",
                         "https://example.test?token=secret", "https://example.test#token",
                         "https://example.test:bad", "https://example.test\n", 123):
            with self.subTest(redirect=redirect), self.assertRaises(AuthConfigurationError):
                load_auth_settings({"SUPABASE_URL": PROJECT, "SUPABASE_PUBLISHABLE_KEY": KEY,
                                    "SUPABASE_REDIRECT_URL": redirect}, {})


class AuthInterfaceTests(OfflineAuthTestCase):
    def setUp(self):
        super().setUp()
        self.settings_patch = patch("src.auth_support.load_auth_settings", return_value=AuthSettings(PROJECT, KEY))
        self.ui_settings_patch = patch("src.auth_ui.load_auth_settings", return_value=AuthSettings(PROJECT, KEY))
        self.settings_patch.start()
        self.ui_settings_patch.start()
        self.request.side_effect = self.provider
        self.account = user()
        for handle in (self.settings_patch, self.ui_settings_patch):
            self.addCleanup(handle.stop)

    def provider(self, http_session, method, url, **kwargs):
        path = self.auth_path(method, url)
        if path == "settings":
            return Response(200, {"mailer_autoconfirm": False, "disable_signup": False, "external": {"email": True}})
        if path in ("signup", "resend", "recover"):
            return self.email_response(path, kwargs)
        if path == "token" and kwargs.get("params") == {"grant_type": "pkce"}:
            return self.exchange_response(kwargs)
        if path in ("token", "verify"):
            return Response(200, token_response())
        if path == "user":
            return Response(200, self.account)
        return Response(204 if path == "logout" else 200, {})

    def app(self):
        app = AuthFlowAppTest(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        return app

    def submit(self, app, label):
        next(button for button in app.button if button.label == label).click().run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])

    def callback(self, app, payload):
        # AppTest does not execute browser JavaScript. Deliver the exact
        # one-shot component event via Streamlit's normal widget protocol,
        # so the registered callback, auth gate and navigation run unchanged.
        widgets = WidgetStates()
        event = widgets.widgets.add()
        event.id = _make_trigger_id(app.get("bidi_component")[0].proto.id, "events")
        event.json_trigger_value = json.dumps([{"event": "callback", "value": payload}])
        app._run(widgets)
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])

    def test_logged_out_screen_loads_no_data_or_dashboard_navigation(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.dataframe), 0)
        self.assertEqual(len(app.get("plotly_chart")), 0)
        self.assertEqual(app.radio(key="auth_mode").value, "Login")
        self.assertFalse(any("Explore records" in e.value for e in app.header))

    def test_missing_configuration_shows_login_and_disables_submission(self):
        with patch("src.auth_ui.load_auth_settings", side_effect=AuthConfigurationError("Authentication is not configured.")):
            app = self.app()
        self.assertTrue(any("not configured" in e.value for e in app.warning))
        self.assertTrue(next(button for button in app.button if button.label == "Login").disabled)
        self.assertEqual(len(app.metric), 0)

    def test_every_direct_dashboard_page_is_blocked_when_logged_out(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            for page in PAGES:
                app = AppTest.from_file(str(ROOT / page)).run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.metric), 0)
                self.assertEqual(len(app.dataframe), 0)
        loader.assert_not_called()

    def test_password_inputs_are_masked_and_do_not_bind_to_url(self):
        app = self.app()
        self.assertEqual(app.text_input(key="auth_login_password").proto.type, TextInputProto.PASSWORD)
        app.radio(key="auth_mode").set_value("Sign Up").run()
        self.assertEqual(app.text_input(key="auth_signup_password").proto.type, TextInputProto.PASSWORD)
        self.assertEqual(app.text_input(key="auth_signup_confirmation").proto.type, TextInputProto.PASSWORD)
        self.assertEqual(dict(app.query_params), {})

    def test_signup_and_email_verification_do_not_open_dashboard(self):
        app = self.app()
        app.radio(key="auth_mode").set_value("Sign Up").run()
        app.text_input(key="auth_signup_email").set_value(EMAIL)
        app.text_input(key="auth_signup_password").set_value(PASSWORD)
        app.text_input(key="auth_signup_confirmation").set_value(PASSWORD)
        self.submit(app, "Sign Up")
        self.assertGreater(len(app.success), 0)
        self.assertEqual(len(app.metric), 0)
        app.radio(key="auth_mode").set_value("Verify Email").run()
        app.text_input(key="auth_verify_email").set_value(EMAIL)
        app.text_input(key="auth_verify_code").set_value("123456")
        self.submit(app, "Verify email")
        self.assertTrue(any("Email verified" in e.value for e in app.success))
        self.assertEqual(len(app.metric), 0)

    def test_verified_login_runs_dashboard_and_logout_closes_it(self):
        from src.dashboard_support import build_dashboard_data
        payload = build_dashboard_data()
        with patch("src.dashboard_support.load_dashboard_data", return_value=payload) as loader:
            app = self.app()
            loader.assert_not_called()
            app.text_input(key="auth_login_email").set_value(EMAIL)
            app.text_input(key="auth_login_password").set_value(PASSWORD)
            self.submit(app, "Login")
            self.assertGreater(loader.call_count, 0)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.metric), 5)
            self.submit(app, "Logout")
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(app.radio(key="auth_mode").value, "Login")

    def test_unverified_login_cannot_load_dashboard(self):
        self.account = user(email_confirmed_at=None)
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            app.text_input(key="auth_login_email").set_value(EMAIL)
            app.text_input(key="auth_login_password").set_value(PASSWORD)
            self.submit(app, "Login")
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("verified email" in e.value for e in app.error))

    def test_forgot_password_recovery_cannot_open_dashboard(self):
        app = self.app()
        app.radio(key="auth_mode").set_value("Forgot Password").run()
        app.text_input(key="auth_recovery_email").set_value(EMAIL)
        self.submit(app, "Send recovery code")
        self.assertTrue(any("If an account exists" in e.value for e in app.success))
        app.text_input(key="auth_recovery_verify_email").set_value(EMAIL)
        app.text_input(key="auth_recovery_code").set_value("123456")
        self.submit(app, "Verify recovery code")
        self.assertEqual(len(app.metric), 0)
        app.text_input(key="auth_reset_password").set_value(PASSWORD)
        app.text_input(key="auth_reset_confirmation").set_value(PASSWORD)
        self.submit(app, "Update password")
        self.assertEqual(app.radio(key="auth_mode").value, "Login")
        self.assertEqual(len(app.metric), 0)

    def test_login_screen_does_not_render_credentials_or_tokens(self):
        app = self.app()
        text = " ".join(str(e.value) for category in (app.markdown, app.caption, app.info, app.warning) for e in category)
        for secret in (KEY, "unit-test-access", "unit-test-refresh", PASSWORD):
            self.assertNotIn(secret, text)

    def test_confirmation_link_opens_dashboard_then_logout_cannot_replay_it(self):
        from src.dashboard_support import build_dashboard_data
        with patch("src.dashboard_support.load_dashboard_data", return_value=build_dashboard_data()):
            app = self.app()
            self.callback(app, self.pkce_link())
            self.assertEqual(len(app.metric), 5)
            self.assertIsInstance(app.session_state[SESSION_KEY], AuthSession)
            self.assertIsNone(app.session_state[EMAIL_LINK_KEY].get("callback"))
            self.assertEqual(dict(app.query_params), {})
            exchanges = [call for call in self.request.call_args_list if call.kwargs.get("params") == {"grant_type": "pkce"}]
            self.assertEqual(len(exchanges), 1)
            self.submit(app, "Logout")
            app.run()
        self.assertEqual(len(app.metric), 0)
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertEqual(app.radio(key="auth_mode").value, "Login")

    def test_unverified_confirmation_link_never_loads_dashboard(self):
        self.account = user(email_confirmed_at=None)
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, self.pkce_link())
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertTrue(any("verified email" in item.value for item in app.info))

    def test_expired_link_displays_sanitized_notice_and_no_dashboard(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, email_link(error=f"otp_expired {KEY} {PASSWORD}"))
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("invalid or expired" in item.value for item in app.info))
        for item in app.info:
            self.assertNotIn(KEY, item.value)
            self.assertNotIn(PASSWORD, item.value)

    def test_recovery_link_opens_password_reset_and_never_dashboard(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, self.pkce_link("recovery"))
            self.assertEqual(app.radio(key="auth_mode").value, "Forgot Password")
            self.assertIsInstance(app.session_state[RECOVERY_KEY], AuthSession)
            self.assertNotIn(SESSION_KEY, app.session_state)
            app.text_input(key="auth_reset_password").set_value(PASSWORD)
            app.text_input(key="auth_reset_confirmation").set_value(PASSWORD)
            self.submit(app, "Update password")
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(app.radio(key="auth_mode").value, "Login")

    def test_recovery_callback_relabelled_signup_can_reset_but_cannot_load_dashboard(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, self.pkce_link("recovery", type="signup"))
            self.assertNotIn(SESSION_KEY, app.session_state)
            self.assertEqual(app.session_state[RECOVERY_KEY].purpose, "recovery")
            self.assertEqual(app.radio(key="auth_mode").value, "Forgot Password")
            app.text_input(key="auth_reset_password").set_value(PASSWORD)
            app.text_input(key="auth_reset_confirmation").set_value(PASSWORD)
            self.submit(app, "Update password")
            self.assertEqual(app.radio(key="auth_mode").value, "Login")
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)

    def test_legacy_recovery_bearer_relabelled_signup_is_rejected_before_http(self):
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, email_link(type="signup"))
        self.request.assert_not_called()
        loader.assert_not_called()
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("cannot be verified safely" in item.value for item in app.info))

    def test_pkce_callback_clears_streamlit_query_code_and_preserves_other_parameters(self):
        app = self.app()
        payload = self.pkce_link("recovery", type="signup")
        app.query_params.update({"code": payload["code"], "type": "signup", "view": ["one", "two"]})
        app.run()
        with patch("src.dashboard_support.load_dashboard_data") as loader:
            self.callback(app, payload)
            app.run()
        loader.assert_not_called()
        self.assertEqual(app.query_params, {"view": ["one", "two"]})
        self.assertNotIn(SESSION_KEY, app.session_state)
        self.assertEqual(app.session_state[RECOVERY_KEY].purpose, "recovery")

    def test_callback_with_missing_configuration_stays_closed(self):
        with patch("src.auth_support.load_auth_settings", side_effect=AuthConfigurationError("Not configured.")), patch("src.dashboard_support.load_dashboard_data") as loader:
            app = self.app()
            self.callback(app, email_link())
        loader.assert_not_called()
        self.assertEqual(len(app.metric), 0)
        self.assertNotIn(SESSION_KEY, app.session_state)


if __name__ == "__main__":
    unittest.main()
