"""Signing in to download (doc/seriessource.md, section 5.5), moved from
limelight's remote_auth tests: discovery, the device flow, the token rules,
renewal and revocation, against a fake site and authorization server on the
local server (tests/localserver.py)."""

import hashlib
import logging

import pytest
from conftest import FakeKeyring
from localserver import Reply, Seen

import seriessource as ss
from seriessource import _web, signin
from seriessource.signin import Token, TokenStore, parse_bearer_challenge, registrable_domain, resource_covers

HOST = "https://data.example.org"
RESOURCE = f"{HOST}/api/v1"
METADATA_URL = f"{HOST}/.well-known/oauth-protected-resource/api/v1"
BODY = b"hdf5 bytes " * 1000
SHA = hashlib.sha256(BODY).hexdigest()
FILE_URL = f"{RESOURCE}/files/node7/{SHA}"
FILE_PATH = f"/api/v1/files/node7/{SHA}"
TOKEN = "good-access-token-0123456789-SECRET"
CHALLENGE = f'Bearer resource_metadata="{METADATA_URL}"'


def _url(url=FILE_URL, body=BODY):
    return ss.Url(url, hashlib.sha256(body).hexdigest(), len(body))


def _protected(token=TOKEN, body=BODY):
    def serve(seen: Seen) -> Reply:
        if seen.headers.get("Authorization") == f"Bearer {token}":
            return Reply(200, body)
        error = ', error="invalid_token"' if "Authorization" in seen.headers else ""
        return Reply(401, b"", {"WWW-Authenticate": CHALLENGE + error})

    return serve


def _replies(*replies):
    queue = list(replies)
    return lambda seen: queue.pop(0) if len(queue) > 1 else queue[0]


GRANTED = Reply(200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 3600, "account": "x@y"})
PENDING = Reply(400, {"error": "authorization_pending"})


def _site(server, *, resource=RESOURCE, authorization_servers=None, issuer=None,
          verification_uri=f"{HOST}/show/devices/approve", token_replies=None, device_extra=None):
    """A protected site: the protected file, its metadata, the issuer and its endpoints."""
    server.route("GET", FILE_URL, _protected())
    server.route("GET", METADATA_URL, Reply(200, {"resource": resource, "scopes_supported": ["read"],
                                                  "authorization_servers": authorization_servers or [HOST]}))
    server.route("GET", f"{HOST}/.well-known/oauth-authorization-server", Reply(200, {
        "issuer": issuer or HOST,
        "device_authorization_endpoint": f"{HOST}/oauth/device_authorization",
        "token_endpoint": f"{HOST}/oauth/token",
        "revocation_endpoint": f"{HOST}/oauth/revoke",
        "grant_types_supported": [signin.DEVICE_CODE_GRANT]}))
    device = {"device_code": "device-code-SECRET", "user_code": "BKDF-QRTW", "verification_uri": verification_uri,
              "verification_uri_complete": verification_uri + "?user_code=BKDF-QRTW", "expires_in": 600,
              "interval": 5}
    device.update(device_extra or {})
    server.route("POST", f"{HOST}/oauth/device_authorization", Reply(200, device))
    server.route("POST", f"{HOST}/oauth/token", _replies(*(token_replies or [PENDING, GRANTED])))
    server.route("POST", f"{HOST}/oauth/revoke", Reply(200, b""))


def _need(server):
    with pytest.raises(ss.NeedsSignIn) as caught:
        ss.downloads.fetch(_url())
    return caught.value


def _plan():
    return signin.discover(FILE_URL, parse_bearer_challenge([CHALLENGE]))


# ---------------------------------------------------------------- the whole flow


def test_the_whole_flow(server, isolated_downloads):
    _site(server)
    need = _need(server)
    assert isinstance(need, ss.SourceMissingError) and need.url == FILE_URL
    plan = need.plan
    assert plan.resource == RESOURCE and plan.scope == "read"
    device = ss.signin.start(plan)
    # Never verification_uri_complete: the reader types the code.
    assert device.verification_uri == f"{HOST}/show/devices/approve" and device.user_code == "BKDF-QRTW"
    token = ss.signin.poll(device)
    assert token.account == "x@y" and sum(isolated_downloads.slept) == 5 + 5  # one wait per poll
    assert ss.signin.store().get(RESOURCE) is token  # kept, in memory

    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    # RFC 8707: the resource on the device authorization and every poll.
    posts = [seen for seen in server.seen if seen.method == "POST"]
    assert posts and all(seen.form["resource"] == RESOURCE and seen.form["client_id"] == "seriessource"
                         for seen in posts)
    gets = server.requests_to(FILE_PATH)
    assert "Authorization" not in gets[0].headers
    assert gets[-1].headers["Authorization"] == f"Bearer {TOKEN}"


def test_reading_raises_needs_sign_in_and_never_prompts(server):
    _site(server)
    with pytest.raises(ss.NeedsSignIn):
        ss.Raw(_url(), "|u1").open()
    assert not server.requests_to("/oauth/device_authorization")


def test_without_the_extra_needs_sign_in_says_to_install_it(server, monkeypatch):
    _site(server)
    monkeypatch.setattr(signin, "installed", lambda: False)
    need = _need(server)
    assert need.plan is None and "install seriessource[signin]" in str(need)
    assert [seen.path for seen in server.seen] == [FILE_PATH]  # no discovery


# ---------------------------------------------------------------- discovery


def test_a_resource_that_does_not_cover_the_url_is_refused(server):
    _site(server, resource=f"{HOST}/api/v2")
    with pytest.raises(ss.SignInRefused, match="does not cover") as caught:
        ss.downloads.fetch(_url())
    assert isinstance(caught.value, ss.SourceMissingError)


def test_an_authorization_server_on_another_domain_is_refused(server):
    _site(server, authorization_servers=["https://sso.university.example.net"])
    with pytest.raises(ss.SignInRefused, match="sign in at example.net; seriessource does not allow that"):
        ss.downloads.fetch(_url())
    assert not [seen for seen in server.seen if seen.host == "sso.university.example.net"]


def test_an_authorization_server_on_a_sibling_host_of_the_same_domain_is_fine(server):
    _site(server, authorization_servers=["https://auth.example.org"])
    issuer = "https://auth.example.org"
    server.route("GET", f"{issuer}/.well-known/oauth-authorization-server", Reply(200, {
        "issuer": issuer, "device_authorization_endpoint": f"{issuer}/device", "token_endpoint": f"{issuer}/token",
        "grant_types_supported": [signin.DEVICE_CODE_GRANT]}))
    plan = _plan()
    assert plan.issuer == issuer and plan.token_endpoint == f"{issuer}/token"


def test_a_wrong_issuer_is_refused(server):
    _site(server, issuer="https://other.example.org")
    with pytest.raises(ss.SignInRefused, match="not https://data.example.org"):
        _plan()


def test_an_issuer_without_the_device_grant_is_refused(server):
    _site(server)
    server.route("GET", f"{HOST}/.well-known/oauth-authorization-server", Reply(200, {
        "issuer": HOST, "token_endpoint": f"{HOST}/oauth/token", "grant_types_supported": ["authorization_code"]}))
    with pytest.raises(ss.SignInError, match="device sign-in"):
        _plan()


def test_resource_metadata_on_another_origin_is_not_fetched(server):
    _site(server)
    challenge = parse_bearer_challenge(['Bearer resource_metadata="https://other.example.org/.well-known/x"'])
    with pytest.raises(ss.SignInRefused, match="another site"):
        signin.discover(FILE_URL, challenge)
    assert server.seen == []


def test_without_resource_metadata_the_well_known_uris_are_tried(server):
    _site(server)
    plan = signin.discover(FILE_URL, parse_bearer_challenge(['Bearer realm="api"']))
    assert plan.resource == RESOURCE
    tried = [seen.path for seen in server.seen if seen.path.startswith("/.well-known/oauth-protected")]
    assert tried[0] == f"/.well-known/oauth-protected-resource{FILE_PATH}"
    assert tried[-1] == "/.well-known/oauth-protected-resource/api/v1"


def test_no_metadata_anywhere_says_so(server):
    with pytest.raises(ss.SignInError, match="does not say where"):
        signin.discover(FILE_URL, None)


def test_issuer_metadata_urls_follow_rfc_8414():
    assert signin.authorization_server_metadata_urls("https://h.example/tenant/a") == [
        "https://h.example/.well-known/oauth-authorization-server/tenant/a",
        "https://h.example/tenant/a/.well-known/openid-configuration"]


def test_a_resource_covers_on_path_segment_boundaries_only():
    assert resource_covers("https://h.example/api/v1", "https://h.example/api/v1/files/x")
    assert resource_covers("https://h.example/api/v1/", "https://h.example/api/v1/files/x")
    assert resource_covers("https://h.example/api/v1", "https://h.example/api/v1")
    assert not resource_covers("https://h.example/data", "https://h.example/data-evil/x")
    assert not resource_covers("https://h.example/api", "https://g.example/api/x")
    assert not resource_covers("https://h.example/api", "https://h.example:8443/api/x")
    assert not resource_covers("https://h.example/api", "http://h.example/api/x")
    assert not resource_covers("https://h.example/api", "https://h.example/api/../admin")
    assert not resource_covers("https://h.example/api", "https://h.example/api/%2e%2e/admin")


def test_registrable_domains_come_from_the_public_suffix_list():
    assert registrable_domain("data.instrument.example.org") == "example.org"
    assert registrable_domain("a.b.example.co.uk") == "example.co.uk"
    assert registrable_domain("one.github.io") == "one.github.io"
    assert registrable_domain("127.0.0.1") == "127.0.0.1"
    assert not signin.same_registrable_domain("a.github.io", "b.github.io")


def test_bearer_challenges_are_parsed():
    challenge = parse_bearer_challenge(
        ['Basic realm="x", Bearer realm="api", error="invalid_token", resource_metadata="https://h/m", scope="a b"'])
    assert challenge.error == "invalid_token" and challenge.resource_metadata == "https://h/m"
    assert challenge.scope == "a b"
    assert parse_bearer_challenge(['Basic realm="x"']) is None
    assert parse_bearer_challenge(["Bearer"]) is not None
    assert parse_bearer_challenge(['Bearer error="a", error="b"']) is None
    assert parse_bearer_challenge(['Bearer realm="a \\"quoted\\" one"']).params["realm"] == 'a "quoted" one'


# ---------------------------------------------------------------- where a token goes


def _signed_in(**fields):
    token = Token(resource=RESOURCE, access_token=TOKEN, **fields)
    ss.signin.store().put(token, remember=False)
    return token


def test_a_same_origin_redirect_keeps_the_token(server):
    moved = f"{RESOURCE}/files/node7/moved"
    server.route("GET", FILE_URL, Reply(302, b"", {"Location": moved}))
    server.route("GET", moved, _protected())
    _signed_in()
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    [seen] = server.requests_to("/api/v1/files/node7/moved")
    assert seen.headers["Authorization"] == f"Bearer {TOKEN}"


def test_a_cross_origin_redirect_drops_the_token(server):
    server.route("GET", FILE_URL, Reply(307, b"", {"Location": "https://store.example.com/bucket/o?X-Sig=abc"}))
    server.route("GET", "https://store.example.com/bucket/o", Reply(200, BODY))
    _signed_in()
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    [seen] = server.requests_to("/bucket/o")
    assert "Authorization" not in seen.headers


def test_a_401_from_a_redirect_target_never_starts_a_sign_in(server):
    server.route("GET", FILE_URL, Reply(302, b"", {"Location": "https://other.example.org/x"}))
    server.route("GET", "https://other.example.org/x", Reply(401, b"", {"WWW-Authenticate": CHALLENGE}))
    with pytest.raises(ss.NoAccess, match="does not sign in to a site it was redirected to") as caught:
        ss.downloads.fetch(_url())
    assert caught.value.status == 401 and not isinstance(caught.value, ss.NeedsSignIn)


def test_a_401_without_a_bearer_challenge_is_no_access(server):
    server.route("GET", FILE_URL, Reply(401, b"", {"WWW-Authenticate": 'Basic realm="x"'}))
    with pytest.raises(ss.NoAccess, match="cannot do"):
        ss.downloads.fetch(_url())


def test_a_token_is_never_sent_outside_its_resource(server):
    url = f"{HOST}/elsewhere/file.h5"
    server.route("GET", url, Reply(200, BODY))
    _signed_in()
    ss.downloads.fetch(_url(url))
    [seen] = server.requests_to("/elsewhere/file.h5")
    assert "Authorization" not in seen.headers


@pytest.mark.parametrize("status", [403, 404])
def test_no_access_names_the_account(server, status):
    server.route("GET", FILE_URL, Reply(status))
    _signed_in(account="x@y")
    with pytest.raises(ss.NoAccess, match="does not let your account x@y read"):
        ss.downloads.fetch(_url())


# ---------------------------------------------------------------- the device flow


def _signed_in_with(server, **site):
    _site(server, **site)
    return ss.signin.poll(ss.signin.start(_plan()))


def test_slow_down_adds_five_seconds_to_this_and_every_later_poll(server, isolated_downloads):
    slow = Reply(400, {"error": "slow_down"})
    _signed_in_with(server, token_replies=[PENDING, slow, PENDING, slow, GRANTED])
    # Each wait is slept in quarter seconds.
    assert sum(isolated_downloads.slept) == 5 + 5 + 10 + 10 + 15


def test_the_interval_defaults_to_five_seconds(server, isolated_downloads):
    _signed_in_with(server, device_extra={"interval": None}, token_replies=[GRANTED])
    assert sum(isolated_downloads.slept) == 5


@pytest.mark.parametrize(("reply", "error", "match"), [
    (Reply(400, {"error": "access_denied"}), ss.SignInDenied, "Denied"),
    (Reply(400, {"error": "expired_token"}), ss.SignInExpired, "start again"),
    (Reply(400, {"error": "invalid_grant"}), ss.SignInError, "invalid_grant")])
def test_a_refused_sign_in_says_why(server, reply, error, match):
    with pytest.raises(error, match=match):
        _signed_in_with(server, token_replies=[PENDING, reply])


def test_polling_stops_at_expires_in(server, monkeypatch):
    _site(server, token_replies=[PENDING])
    now = [0.0]
    monkeypatch.setattr(_web, "clock", lambda: now[0])
    monkeypatch.setattr(_web, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    with pytest.raises(ss.SignInExpired):
        ss.signin.poll(ss.signin.start(_plan()))
    assert len(server.requests_to("/oauth/token")) == 600 // 5 - 1


def test_polling_can_be_cancelled(server):
    _site(server)
    with pytest.raises(ss.SignInCancelled):
        ss.signin.poll(ss.signin.start(_plan()), cancelled=lambda: True)
    assert not server.requests_to("/oauth/token")


def test_insufficient_scope_signs_in_again_for_that_scope(server):
    _site(server)
    server.route("GET", FILE_URL, Reply(403, b"", {
        "WWW-Authenticate": 'Bearer error="insufficient_scope", scope="read export"'}))
    _signed_in()
    with pytest.raises(ss.NeedsSignIn, match="with more access") as caught:
        ss.downloads.fetch(_url())
    assert caught.value.plan.scope == "read export"
    ss.signin.start(caught.value.plan)
    [device] = server.requests_to("/oauth/device_authorization")
    assert device.form["scope"] == "read export"


@pytest.mark.parametrize("uri", ["http://data.example.org/approve", "https://evil.example.net/approve",
                                 "https://data.example.org.evil.net/x"])
def test_a_verification_uri_off_https_or_off_the_domain_is_refused(server, uri):
    _site(server, verification_uri=uri)
    with pytest.raises(ss.SignInRefused):
        ss.signin.start(_plan())


# ---------------------------------------------------------------- renewal and revocation


def test_an_invalid_token_is_renewed_with_the_refresh_token(server, monkeypatch):
    _site(server)
    server.route("POST", f"{HOST}/oauth/token",
                 Reply(200, {"access_token": TOKEN, "token_type": "Bearer", "refresh_token": "refresh-2-SECRET"}))
    keychain = FakeKeyring()
    monkeypatch.setattr(signin, "_store", TokenStore(keyring_backend=keychain))
    stale = Token(resource=RESOURCE, access_token="stale-token-SECRET-0000", refresh_token="refresh-1-SECRET",
                  token_endpoint=f"{HOST}/oauth/token")
    ss.signin.store().put(stale, remember=True)
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    [renewal] = server.requests_to("/oauth/token")
    assert renewal.form["grant_type"] == "refresh_token" and renewal.form["resource"] == RESOURCE
    assert "refresh-2-SECRET" in str(keychain.entries)


def test_an_expired_token_is_renewed_before_it_is_sent(server):
    _site(server)
    server.route("POST", f"{HOST}/oauth/token", Reply(200, {"access_token": TOKEN, "token_type": "Bearer"}))
    _signed_in(refresh_token="refresh-1-SECRET", token_endpoint=f"{HOST}/oauth/token", expires_at=0.0)
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    assert len(server.requests_to(FILE_PATH)) == 1


def test_a_renewal_the_server_refuses_asks_for_a_sign_in(server):
    _site(server)
    server.route("POST", f"{HOST}/oauth/token", Reply(400, {"error": "invalid_grant"}))
    _signed_in(refresh_token="refresh-1-SECRET", token_endpoint=f"{HOST}/oauth/token")
    server.route("GET", FILE_URL, Reply(401, b"", {"WWW-Authenticate": CHALLENGE + ', error="invalid_token"'}))
    with pytest.raises(ss.NeedsSignIn):
        ss.downloads.fetch(_url())


def test_tokens_never_reach_logs_or_errors_and_sign_out_revokes(server, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    _site(server)
    monkeypatch.setattr(signin, "_store", TokenStore(keyring_backend=FakeKeyring()))
    token = _signed_in(refresh_token="refresh-SECRET-abcdef", account="x@y",
                       revocation_endpoint=f"{HOST}/oauth/revoke")
    ss.signin.store().put(token, remember=True)
    texts = [repr(token), str(token), repr(ss.signin.store().sign_ins())]
    server.route("GET", FILE_URL, Reply(404, b""))
    with pytest.raises(ss.NoAccess) as caught:
        ss.downloads.fetch(_url())
    texts += [str(caught.value), repr(caught.value)]
    server.route("GET", FILE_URL, Reply(302, b"", {"Location": "http://data.example.org/x"}))
    with pytest.raises(ss.DownloadRefused) as refused:
        ss.downloads.fetch(_url())
    texts.append(str(refused.value))
    assert ss.signin.store().sign_out(RESOURCE)
    texts.append(caplog.text)
    for text in texts:
        assert TOKEN not in text and "refresh-SECRET" not in text
    assert signin.mask_token(TOKEN) == "Bearer …CRET"
    # Revoked on sign-out (RFC 7009), the refresh token first; then forgotten.
    revokes = server.requests_to("/oauth/revoke")
    assert [seen.form["token_type_hint"] for seen in revokes] == ["refresh_token", "access_token"]
    assert ss.signin.store().get(RESOURCE) is None and not ss.signin.store().sign_out(RESOURCE)


# ---------------------------------------------------------------- the store


def test_a_remembered_sign_in_keeps_only_the_refresh_token_in_the_keychain():
    keychain = FakeKeyring()
    store = TokenStore(keyring_backend=keychain)
    assert store.put(Token(resource=RESOURCE, access_token=TOKEN, refresh_token="refresh-1-SECRET"), remember=True)
    assert TOKEN not in str(keychain.entries) and "refresh-1-SECRET" in str(keychain.entries)
    again = TokenStore(keyring_backend=keychain)
    [loaded] = again.sign_ins()
    assert loaded.resource == RESOURCE and loaded.access_token is None and loaded.remembered
    again.forget(RESOURCE)
    assert TokenStore(keyring_backend=keychain).sign_ins() == []


def test_an_unremembered_sign_in_stays_in_memory():
    keychain = FakeKeyring()
    store = TokenStore(keyring_backend=keychain)
    store.put(Token(resource=RESOURCE, access_token=TOKEN), remember=False)
    assert store.token_for(FILE_URL).access_token == TOKEN
    assert TOKEN not in str(keychain.entries)
    assert TokenStore(keyring_backend=keychain).sign_ins() == []


def test_without_a_keychain_tokens_are_memory_only():
    store = TokenStore(keyring_backend=None)
    assert not store.keychain_available()
    assert store.put(Token(resource=RESOURCE, access_token=TOKEN), remember=True) is False
    assert store.token_for(FILE_URL) is not None


# ---------------------------------------------------------------- tokens from the environment


def test_the_environment_gives_one_token_for_one_resource(server, monkeypatch):
    server.route("GET", FILE_URL, _protected())
    other = f"{HOST}/elsewhere/file.h5"
    server.route("GET", other, Reply(200, b"other"))
    monkeypatch.setenv(signin.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(signin.RESOURCE_ENV, RESOURCE)
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY
    ss.downloads.fetch(_url(other, b"other"))
    assert server.requests_to(FILE_PATH)[0].headers["Authorization"] == f"Bearer {TOKEN}"
    assert "Authorization" not in server.requests_to("/elsewhere/file.h5")[0].headers


def test_the_environment_token_works_without_the_extra(server, monkeypatch):
    server.route("GET", FILE_URL, _protected())
    monkeypatch.setattr(signin, "installed", lambda: False)
    monkeypatch.setenv(signin.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(signin.RESOURCE_ENV, RESOURCE)
    assert ss.downloads.fetch(_url())[0].read_bytes() == BODY


@pytest.mark.parametrize("env", [{signin.TOKEN_ENV: TOKEN}, {signin.RESOURCE_ENV: RESOURCE},
                                 {signin.TOKEN_ENV: TOKEN, signin.RESOURCE_ENV: "http://data.example.org/api"},
                                 {signin.TOKEN_ENV: "two words", signin.RESOURCE_ENV: RESOURCE}])
def test_environment_tokens_set_wrongly_raise(server, monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ss.SignInError, match="SERIESSOURCE_BEARER"):
        ss.downloads.fetch(_url())
    assert server.seen == []
