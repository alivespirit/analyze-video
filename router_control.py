"""Huawei WS5200 router control (stdlib only — no extra dependencies).

Drives the router's own web-UI JSON API, exactly like the browser does:

1. GET  /html/index.html            -> SessionID cookie + csrf_param/csrf_token (meta tags)
2. POST /api/system/user_login_nonce  {username, firstnonce}          -> salt, iterations, servernonce
3. POST /api/system/user_login_proof  {clientproof, finalnonce}       -> serversignature (verified)
4. POST /api/service/reboot.cgi       {csrf}                          -> router reboots

Every POST carries ``{"csrf": {"csrf_param", "csrf_token"}}`` and every response returns the
next token pair, which must be used for the following request.

Login is SCRAM-SHA256 as implemented by Huawei's CryptoJS ``SCRAM`` helper. Note the quirk:
CryptoJS ``HmacSHA256(message, key)`` takes (message, key), so Huawei's
``hmac(saltPwd, "Client Key")`` is HMAC with key="Client Key" over the salted password
(and likewise for the signatures, keyed by the auth message).

CLI:
    python router_control.py --check     # login + logout only (safe)
    python router_control.py --reboot    # actually reboot the router

Config (env, all optional): ROUTER_URL (default http://192.168.1.1), ROUTER_USERNAME,
ROUTER_PASSWORD, or ROUTER_SECRET_FILE pointing to a file with ``username=`` / ``password=`` lines.
"""

import hashlib
import hmac
import http.cookiejar
import json
import logging
import os
import re
import secrets
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_ROUTER_URL = "http://192.168.1.1"


class RouterError(Exception):
    pass


def load_credentials(secret_file=None):
    """Return (username, password) from env or a ``key=value`` secret file."""
    user = os.getenv("ROUTER_USERNAME")
    pwd = os.getenv("ROUTER_PASSWORD")
    path = secret_file or os.getenv("ROUTER_SECRET_FILE")
    if (not user or not pwd) and path:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            for line in f:
                key, sep, val = line.strip().partition("=")
                if not sep:
                    continue
                key = key.strip().lower()
                if key == "username" and not user:
                    user = val.strip()
                elif key == "password" and not pwd:
                    pwd = val.strip()
    if not user or not pwd:
        raise RouterError("router credentials not configured")
    return user, pwd


def _hmac(key, msg):
    if isinstance(key, str):
        key = key.encode()
    if isinstance(msg, str):
        msg = msg.encode()
    return hmac.new(key, msg, hashlib.sha256).digest()


class HuaweiRouter:
    def __init__(self, base_url=DEFAULT_ROUTER_URL, timeout=10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.csrf = None
        # ProxyHandler({}) — never route LAN admin traffic through an env-configured proxy.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
        )

    # -- transport ---------------------------------------------------------
    def _request(self, path, body=None):
        url = self.base_url + path
        headers = {
            "X-Requested-With": "XMLHttpRequest",
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "_ResponseFormat": "JSON",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers)
        with self._opener.open(req, timeout=self.timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    @staticmethod
    def _parse_json(text):
        text = text.strip()
        # Some Huawei firmwares wrap JSON as ``while(1); /*{...}*/``.
        m = re.search(r"/\*(.*)\*/\s*$", text, re.S)
        if m:
            text = m.group(1)
        return json.loads(text) if text else {}

    def _post(self, path, data=None):
        if self.csrf is None:
            raise RouterError("no CSRF token (call open_session first)")
        body = {"csrf": self.csrf}
        if data is not None:
            body["data"] = data
        res = self._parse_json(self._request(path, body))
        if isinstance(res, dict) and res.get("csrf_param") and res.get("csrf_token"):
            self.csrf = {"csrf_param": res["csrf_param"], "csrf_token": res["csrf_token"]}
        return res

    # -- session -----------------------------------------------------------
    def open_session(self):
        html = self._request("/html/index.html")
        param = re.search(r'name="csrf_param"\s+content="([^"]+)"', html)
        token = re.search(r'name="csrf_token"\s+content="([^"]+)"', html)
        if not param or not token:
            raise RouterError("CSRF meta tags not found on router login page")
        self.csrf = {"csrf_param": param.group(1), "csrf_token": token.group(1)}

    def login(self, username, password):
        self.open_session()
        first_nonce = secrets.token_hex(32)
        res = self._post("/api/system/user_login_nonce",
                         {"username": username, "firstnonce": first_nonce})
        if not isinstance(res, dict) or res.get("err") != 0:
            raise RouterError(f"login nonce rejected: {_summ(res)}")
        salt = bytes.fromhex(res["salt"])
        iterations = int(res["iterations"])
        server_nonce = res["servernonce"]
        auth_msg = f"{first_nonce},{server_nonce},{server_nonce}"

        salted = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations, 32)
        client_key = _hmac("Client Key", salted)
        server_key = _hmac("Server Key", salted)
        stored_key = hashlib.sha256(client_key).digest()
        client_sig = _hmac(auth_msg, stored_key)
        client_proof = bytes(a ^ b for a, b in zip(client_key, client_sig)).hex()

        res = self._post("/api/system/user_login_proof",
                         {"clientproof": client_proof, "finalnonce": server_nonce})
        if not isinstance(res, dict) or res.get("err") != 0:
            raise RouterError(f"login proof rejected (wrong password?): {_summ(res)}")
        # Verify the router knows the password too (mutual auth, as the web UI does).
        expected = _hmac(auth_msg, server_key).hex()
        if res.get("serversignature") != expected:
            raise RouterError("router server signature mismatch")
        return res

    def logout(self):
        try:
            self._post("/api/system/user_logout", {})
        except Exception as e:  # best effort
            logger.debug("Router logout failed: %s", e)

    def get(self, api_path):
        return self._parse_json(self._request(api_path))

    def reboot(self):
        """POST the reboot request. The router may drop the connection mid-response."""
        try:
            res = self._post("/api/service/reboot.cgi")
        except urllib.error.HTTPError as e:
            raise RouterError(f"reboot request failed: HTTP {e.code}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            # Connection reset/timeout right after the POST usually means it's rebooting.
            logger.info("Router reboot request: connection dropped (%s) — assuming reboot", e)
            return {"errcode": 0, "dropped": True}
        if isinstance(res, dict) and res.get("errcode", 0) not in (0, None):
            raise RouterError(f"reboot rejected: {_summ(res)}")
        return res


def _summ(res):
    if isinstance(res, dict):
        return {k: v for k, v in res.items() if k not in ("csrf_param", "csrf_token")}
    return res


def reboot_router(base_url=None, username=None, password=None, timeout=10, dry_run=False):
    """Log in and reboot (or just log in/out when ``dry_run``). Returns (ok, message). Never raises."""
    try:
        if not username or not password:
            username, password = load_credentials()
        router = HuaweiRouter(base_url or os.getenv("ROUTER_URL", DEFAULT_ROUTER_URL), timeout)
        router.login(username, password)
        if dry_run:
            router.logout()
            return True, "login OK (dry run, no reboot)"
        router.reboot()
        return True, "reboot requested"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Huawei WS5200 router control")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="login + logout only")
    g.add_argument("--reboot", action="store_true", help="reboot the router")
    ap.add_argument("--url", default=None)
    ap.add_argument("--secret-file", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    u, p = load_credentials(args.secret_file)
    ok, msg = reboot_router(args.url, u, p, dry_run=args.check)
    print(("OK: " if ok else "FAIL: ") + msg)
    raise SystemExit(0 if ok else 1)
