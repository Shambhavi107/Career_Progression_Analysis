"""Native Streamlit authentication screens; all account operations use Supabase."""

import streamlit as st

from src.auth_support import (
    AuthError, AuthConfigurationError, AuthSession, NOTICE_KEY, RECOVERY_KEY,
    SESSION_KEY, SupabaseAuth, accept_email_link, load_auth_settings, logout,
)


# PKCE email links return a code plus an opaque flow handle. Only the server
# holds the matching verifier and requested purpose. Legacy bearer fragments
# are stripped and rejected; their browser-controlled type grants no access.
EMAIL_LINK_KEY = "auth_email_link_callback"
EMAIL_LINK_JS = """
export default function(component) {
    const { setTriggerValue } = component;
    const capture = () => {
        const url = new URL(window.location.href);
        const fragment = new URLSearchParams(url.hash.slice(1));
        const fields = ['access_token', 'refresh_token', 'token_type', 'type',
                        'expires_in', 'expires_at', 'error', 'error_code',
                        'error_description', 'code', 'token_hash', 'auth_flow'];
        if (!fields.some(name => fragment.has(name) || url.searchParams.has(name))) {
            return;
        }
        let payload = {error: 'invalid_callback'};
        const duplicates = fields.some(name => fragment.getAll(name).length > 1
            || url.searchParams.getAll(name).length > 1
            || (fragment.has(name) && url.searchParams.has(name)));
        const bearerFields = ['access_token', 'refresh_token', 'token_hash'];
        if (!duplicates && !bearerFields.some(name =>
                fragment.has(name) || url.searchParams.has(name))) {
            payload = {
                code: url.searchParams.get('code'),
                auth_flow: fragment.get('auth_flow'),
                error: fragment.get('error') || url.searchParams.get('error')
            };
        }
        url.hash = '';
        fields.forEach(name => url.searchParams.delete(name));
        // Remove the one-use code/handle or rejected bearer credentials first.
        window.history.replaceState(window.history.state, '',
            url.pathname + url.search);
        setTriggerValue('callback', payload);
    };
    capture();
    window.addEventListener('hashchange', capture);
    return () => window.removeEventListener('hashchange', capture);
}
"""
_email_link_bridge = st.components.v2.component(
    "career_email_link", js=EMAIL_LINK_JS,
)


def _on_email_link():
    event = st.session_state.get(EMAIL_LINK_KEY, {})
    payload = event.get("callback") if isinstance(event, dict) else None
    # replaceState scrubs the browser immediately; also remove the original
    # request's code from Streamlit so a later rerun cannot restore it.
    for name in ("code", "auth_flow", "type", "access_token", "refresh_token",
                 "token_type", "expires_in", "expires_at", "token_hash",
                 "error", "error_code", "error_description"):
        if name in st.query_params:
            del st.query_params[name]
    accept_email_link(payload)


def handle_email_link_callback():
    """Mount before the auth gate; only server validation can establish login."""
    _email_link_bridge(key=EMAIL_LINK_KEY, on_callback_change=_on_email_link)


def _login(client):
    st.subheader("Welcome back")
    st.caption("Log in with your verified email to open the dashboard.")
    with st.form("auth_login_form", clear_on_submit=True, border=False):
        email = st.text_input("Email address", type="email", key="auth_login_email")
        password = st.text_input("Password", type="password", autocomplete="current-password", key="auth_login_password")
        submitted = st.form_submit_button("Login", type="primary", width="stretch", disabled=client is None)
    if submitted:
        try:
            session = client.sign_in(email, password)
        except AuthError as error:
            st.error(str(error))
        else:
            st.session_state.clear()
            st.session_state[SESSION_KEY] = session
            st.rerun()


def _signup(client):
    st.subheader("Create your account")
    st.caption("Open registration. Click your email confirmation link within 10 minutes.")
    with st.form("auth_signup_form", clear_on_submit=True, border=False):
        email = st.text_input("Email address", type="email", key="auth_signup_email")
        password = st.text_input("Password", type="password", key="auth_signup_password")
        confirmation = st.text_input("Confirm password", type="password", key="auth_signup_confirmation")
        st.caption("Use 12–128 characters. Public registration grants standard dashboard access only.")
        submitted = st.form_submit_button("Sign Up", type="primary", width="stretch", disabled=client is None)
    if submitted:
        try:
            client.sign_up(email, password, confirmation)
        except AuthError as error:
            st.error(str(error))
        else:
            st.success("If registration is available for this address, check your email and click the confirmation link. It returns you to this app and signs you in after verification. If your email includes a code, you can still use Verify Email.")


def _verify(client):
    st.subheader("Verify your email")
    st.caption("Click the confirmation link in your email to verify and sign in. If your email includes a code, enter it below, then log in.")
    with st.form("auth_verify_form", clear_on_submit=True, border=False):
        email = st.text_input("Email address", type="email", key="auth_verify_email")
        code = st.text_input("Email verification code", autocomplete="one-time-code", key="auth_verify_code")
        submitted = st.form_submit_button("Verify email", type="primary", width="stretch", disabled=client is None)
        resend = st.form_submit_button("Resend verification code", width="stretch", disabled=client is None)
    if submitted or resend:
        try:
            if resend:
                client.resend_verification(email)
            else:
                revoked = client.verify_email(email, code)
        except AuthError as error:
            st.error(str(error))
        else:
            st.success("If the address needs verification, a new confirmation email has been requested. Click its link, or use its code if included." if resend else "Email verified. Select Login to continue.")
            if not resend and not revoked:
                st.info("Email verification succeeded; the service could not confirm revocation of its temporary session. No dashboard session was stored.")


def _recovery(client):
    st.subheader("Reset your password")
    recovery = st.session_state.get(RECOVERY_KEY)
    if isinstance(recovery, AuthSession):
        st.caption("Recovery verified. Choose a new password, then log in again.")
        with st.form("auth_reset_form", clear_on_submit=True, border=False):
            password = st.text_input("New password", type="password", key="auth_reset_password")
            confirmation = st.text_input("Confirm new password", type="password", key="auth_reset_confirmation")
            submitted = st.form_submit_button("Update password", type="primary", width="stretch", disabled=client is None)
        if submitted:
            try:
                revoked = client.reset_password(recovery, password, confirmation)
            except AuthError as error:
                if error.code == "expired":
                    st.session_state.pop(RECOVERY_KEY, None)
                st.error(str(error))
            else:
                st.session_state.clear()
                st.session_state[NOTICE_KEY] = "Password updated. Please log in with your new password."
                if not revoked:
                    st.session_state[NOTICE_KEY] += " The service could not confirm revocation of other sessions; this browser's recovery session has been removed."
                st.rerun()
        if st.button("Start recovery again", key="auth_restart_recovery"):
            st.session_state.pop(RECOVERY_KEY, None)
            st.rerun()
        return
    st.caption("Request a recovery email and click its link to choose a new password. If your email includes a code, you can enter it below.")
    with st.form("auth_recovery_request", clear_on_submit=True, border=False):
        email = st.text_input("Email address", type="email", key="auth_recovery_email")
        submitted = st.form_submit_button("Send recovery code", type="primary", width="stretch", disabled=client is None)
    if submitted:
        try:
            client.request_recovery(email)
        except AuthError as error:
            st.error(str(error))
        else:
            st.success("If an account exists for this address, a recovery email has been requested.")
    with st.expander("I have a recovery code", expanded=True):
        with st.form("auth_recovery_verify", clear_on_submit=True, border=False):
            email = st.text_input("Account email", type="email", key="auth_recovery_verify_email")
            code = st.text_input("Recovery code", autocomplete="one-time-code", key="auth_recovery_code")
            submitted = st.form_submit_button("Verify recovery code", width="stretch", disabled=client is None)
        if submitted:
            try:
                session = client.verify_recovery(email, code)
            except AuthError as error:
                st.error(str(error))
            else:
                # A recovery session must never be mistaken for dashboard login.
                st.session_state[RECOVERY_KEY] = session
                st.rerun()


def render_auth_screen():
    """The only registered page for an unauthenticated visitor."""
    try:
        client = SupabaseAuth(load_auth_settings())
        configuration_error = None
    except AuthConfigurationError as error:
        client, configuration_error = None, str(error)
    with st.container(key="auth_shell"):
        st.html('<div class="dashboard-eyebrow">CAREER / ANALYTICS · SECURE ACCESS</div>')
        st.title("Career Progression Analysis")
        st.caption("A considered view of career patterns. A secure place to explore them.")
        left, right = st.columns([.9, 1.1], gap="large")
        with left:
            with st.container(key="auth_intro"):
                st.html('<div class="auth-monogram" aria-hidden="true">CA</div>')
                st.header("Clarity for every career conversation.")
                st.write("Explore career clusters, promotion gaps, retention opportunities and managerial insights in one workspace.")
                st.caption("EMAIL VERIFICATION REQUIRED")
                st.write("Your account opens the existing historical analysis. Public accounts have no evaluator or administrator privileges.")
                st.caption("The source dataset stays on the application server. Authenticated users can view and download the existing dashboard tables.")
        with right:
            with st.container(key="auth_panel", border=True):
                mode = st.radio("Account access", ["Login", "Sign Up", "Forgot Password", "Verify Email"], horizontal=True, key="auth_mode")
                if mode != "Forgot Password":
                    st.session_state.pop(RECOVERY_KEY, None)
                if configuration_error:
                    st.warning(configuration_error)
                    st.caption("The app owner must configure SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, public email sign-ups, confirmation emails, and the app redirect URL. Dashboard access remains closed.")
                notice = st.session_state.pop(NOTICE_KEY, None)
                if notice:
                    st.info(notice)
                {"Login": _login, "Sign Up": _signup, "Forgot Password": _recovery, "Verify Email": _verify}[mode](client)
                st.caption("Use the eye icon in a password field to show or hide its value.")
                st.caption("Authentication is provided by Supabase. A new browser session requires login; no persistent login cookie is stored.")


def render_account_controls(user):
    with st.sidebar:
        st.divider()
        st.caption("ACCOUNT")
        st.text(user.email)
        st.caption(f"Access: {user.role.title()}")
        st.button("Logout", key="auth_logout", width="stretch", on_click=logout)
