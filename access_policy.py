"""Access policy for one trusted workspace, local or authenticated HTTPS."""
from base64 import b64encode
import re
import secrets
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.requests import HTTPConnection
from starlette.responses import PlainTextResponse


def public_origin(value):
    value = value.strip().rstrip("/").lower()
    if not value:
        return ""
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.port == 0 or url.netloc.endswith(":")
            or url.hostname in ("127.0.0.1", "localhost", "::1")
            or value != f"https://{url.netloc}"):
        raise ValueError("MOTION_PUBLIC_ORIGIN 需填写完整的 HTTPS 站点地址，不含路径")
    return value.removesuffix(":443")


class AccessPolicy:
    def __init__(self, app, public_url="", password=""):
        self.app = app
        self.public_url = public_origin(public_url)
        if self.public_url and not password.strip():
            raise ValueError("公网模式须设置工作站密码")
        self.authorization = b"Basic " + b64encode(("studio:" + password).encode())
        # Some browsers do not repeat HTTP Basic credentials during a WSS
        # upgrade. Only an authenticated page can receive this session cookie.
        self.ws_session = secrets.token_urlsafe(32)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        host = headers.get("host", "").lower()
        secure = scope["scheme"] in ("https", "wss")
        site = ("https://" if secure else "http://") + host
        origin = headers.get("origin")
        ws = scope["type"] == "websocket"
        allowed = origin is None or origin == site
        if self.public_url:
            allowed &= (site == self.public_url and (not ws or origin == site)
                        and not scope["path"].startswith(("/api/imu/", "/ws/imu")))
            authenticated = secrets.compare_digest(headers.get("authorization", "").encode(), self.authorization)
            if ws:
                cookie = HTTPConnection(scope).cookies.get("__Host-motion-ws", "")
                allowed &= authenticated or secrets.compare_digest(cookie.encode(), self.ws_session.encode())
            elif allowed and not authenticated:
                return await PlainTextResponse("请使用工作站账号登录", 401, headers={
                    "WWW-Authenticate": 'Basic realm="Motion Studio", charset="UTF-8"',
                    "Cache-Control": "no-store",
                })(scope, receive, send)
            elif allowed and scope["path"] == "/":
                async def with_cookie(message):
                    if message["type"] == "http.response.start" and message["status"] == 200:
                        cookie = f"__Host-motion-ws={self.ws_session}; Path=/; Secure; HttpOnly; SameSite=Strict"
                        message.setdefault("headers", []).extend([
                            (b"set-cookie", cookie.encode()), (b"x-frame-options", b"DENY"),
                            (b"permissions-policy", b"camera=(self), bluetooth=(self), microphone=()"),
                        ])
                    await send(message)
                return await self.app(scope, receive, with_cookie)
        else:
            # Do not expose an unauthenticated local workstation via a public host.
            local = re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?", host)
            peer = scope.get("client")
            allowed &= bool(local) and (not peer or peer[0] in ("127.0.0.1", "::1"))
        if allowed:
            return await self.app(scope, receive, send)
        if ws:
            await send({"type": "websocket.close", "code": 1008})
        else:
            await PlainTextResponse("访问被拒绝，请检查 HTTPS 入口、登录和站点配置。", 403)(scope, receive, send)
