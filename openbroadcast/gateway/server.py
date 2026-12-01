"""Loopback MCP gateway (Streamable HTTP, JSON responses) + stdio bridge.

Endpoint: ``http://127.0.0.1:<port>/gateway`` where port is the first free one
in 18100-18109. The chosen port is published base64-encoded in
``<config dir>/gateway.json`` (``{"port": N}``) exactly like the original.
"""
from __future__ import annotations

import base64
import json
import secrets
import socket
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from ..branding import APP_NAME, APP_VERSION, MCP_PORT_RANGE, MCP_SERVER_NAME
from ..core.log import get_logger
from ..core.paths import config_dir
from .tools import ToolError, Tools, instructions

log = get_logger("gateway")

SUPPORTED_PROTOCOLS = ["2025-06-18", "2025-03-26", "2024-11-05"]
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def gateway_file():
    return config_dir() / "gateway.json"


def read_gateway_port() -> Optional[int]:
    try:
        raw = gateway_file().read_text().strip()
        return int(json.loads(base64.b64decode(raw))["port"])
    except Exception:  # noqa: BLE001
        return None


class _Handler(BaseHTTPRequestHandler):
    server_version = f"{MCP_SERVER_NAME}/{APP_VERSION}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet
        log.debug("http: " + fmt, *args)

    # ------------------------------------------------------------ guards
    def _loopback_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        if host and host not in LOOPBACK_HOSTS:
            return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                from urllib.parse import urlparse
                o = urlparse(origin).hostname or ""
            except Exception:  # noqa: BLE001
                return False
            if o.lower() not in {"127.0.0.1", "localhost", "::1"}:
                return False
            # a page on another local port (any local web server) is still another origin
            try:
                port = urlparse(origin).port
            except ValueError:
                return False
            if port != self.server.server_address[1]:
                return False
        return True

    def _send(self, code: int, body: Optional[bytes] = None, ctype: str = "application/json",
              headers: Optional[dict] = None):
        self.send_response(code)
        if body is not None:
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body or b"")))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    # ------------------------------------------------------------ verbs
    def do_GET(self):
        if not self._loopback_ok():
            return self._send(403, b'{"error":"forbidden"}')
        if self.path.rstrip("/") in ("", "/info"):
            g = self.server.gateway  # type: ignore[attr-defined]
            html = (f"<html><body style='font-family:sans-serif;background:#16161a;color:#eee;padding:24px'>"
                    f"<h2>{APP_NAME} agent gateway</h2><p>MCP endpoint: <code>{g.url}</code></p>"
                    f"<pre>{json.dumps(g.client_config(), indent=2)}</pre></body></html>").encode()
            return self._send(200, html, "text/html; charset=utf-8")
        if self.path.startswith("/gateway"):
            # no server-initiated SSE stream
            return self._send(405, b"", headers={"Allow": "POST, DELETE"})
        self._send(404, b'{"error":"not found"}')

    def do_DELETE(self):
        if not self._loopback_ok():
            return self._send(403, b'{"error":"forbidden"}')
        sid = self.headers.get("Mcp-Session-Id")
        self.server.gateway.sessions.discard(sid)  # type: ignore[attr-defined]
        self._send(200, b"")

    def do_POST(self):
        if not self._loopback_ok():
            return self._send(403, b'{"error":"forbidden: non-loopback host or origin"}')
        if not self.path.startswith("/gateway"):
            return self._send(404, b'{"error":"not found"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            return self._send(413, b'{"error":"payload too large"}')
        raw = self.rfile.read(n)
        try:
            msg = json.loads(raw or b"null")
        except json.JSONDecodeError:
            return self._send(400, json.dumps({"jsonrpc": "2.0", "id": None, "error": {
                "code": -32700, "message": "Parse error"}}).encode())
        gw = self.server.gateway  # type: ignore[attr-defined]
        headers = {}
        if isinstance(msg, list):
            replies = [r for r in (gw.handle(m, headers) for m in msg) if r is not None]
            if not replies:
                return self._send(202, b"", headers=headers)
            return self._send(200, json.dumps(replies).encode(), headers=headers)
        reply = gw.handle(msg, headers)
        if reply is None:
            return self._send(202, b"", headers=headers)
        self._send(200, json.dumps(reply).encode(), headers=headers)


class GatewayServer:
    def __init__(self, engine, host: str = "127.0.0.1", ports=MCP_PORT_RANGE):
        self.engine = engine
        self.tools = Tools(engine)
        self.host = host
        self.ports = ports
        self.port: Optional[int] = None
        self.httpd: Optional[ThreadingHTTPServer] = None
        self.sessions: set = set()
        self._thread: Optional[threading.Thread] = None
        self.calls = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/gateway" if self.port else ""

    def client_config(self) -> dict:
        exe = sys.executable
        if getattr(sys, "frozen", False):
            from pathlib import Path
            cli = Path(exe).with_name("OpenBroadcastCLI.exe" if sys.platform == "win32" else "OpenBroadcastCLI")
            stdio = {"command": str(cli if cli.exists() else exe), "args": ["--mcp-stdio"]}
        else:
            stdio = {"command": exe, "args": ["-m", "openbroadcast", "--mcp-stdio"]}
        return {"mcpServers": {MCP_SERVER_NAME: {"type": "http", "url": self.url}},
                "stdio": {"mcpServers": {MCP_SERVER_NAME: stdio}}}

    def start(self) -> None:
        last = None
        for p in self.ports:
            try:
                httpd = ThreadingHTTPServer((self.host, p), _Handler)
                httpd.daemon_threads = True
                httpd.gateway = self  # type: ignore[attr-defined]
                self.httpd = httpd
                self.port = p
                break
            except OSError as e:
                last = e
        if self.httpd is None:
            raise OSError(f"No free gateway port in {self.ports}: {last}")
        try:
            gateway_file().write_text(base64.b64encode(json.dumps({"port": self.port}).encode()).decode())
        except OSError as e:
            log.warning("could not write gateway.json: %s", e)
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="mcp-gateway", daemon=True)
        self._thread.start()
        log.info("Agent gateway listening on %s", self.url)

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.httpd = None

    # ---------------------------------------------------------- JSON-RPC
    def handle(self, msg: Any, headers: dict) -> Optional[dict]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if mid is None:  # notification
            return None
        try:
            if method == "initialize":
                req = params.get("protocolVersion")
                ver = req if req in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
                sid = secrets.token_hex(16)
                self.sessions.add(sid)
                headers["Mcp-Session-Id"] = sid
                result = {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": MCP_SERVER_NAME, "title": f"{APP_NAME} gateway",
                                         "version": APP_VERSION},
                          "instructions": instructions()}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools.defs}
            elif method == "tools/call":
                result = self.call_tool(params.get("name", ""), params.get("arguments") or {})
            elif method in ("resources/list", "prompts/list"):
                result = {method.split("/")[0]: []}
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as e:  # noqa: BLE001
            log.exception("gateway error")
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def call_tool(self, name: str, args: dict) -> dict:
        self.calls += 1
        h = self.tools.handlers.get(name)
        if h is None:
            err = ToolError(-32602, f"Unknown tool '{name}'")
            return {"content": [{"type": "text", "text": str(err)}], "structuredContent": err.payload(),
                    "isError": True}
        try:
            if not isinstance(args, dict):
                raise ToolError(-32602, "arguments must be an object")
            if "_version" in args and args["_version"] != 1:
                raise ToolError(-32001, "Unsupported _version; use 1")
            args = {k: v for k, v in args.items() if k != "_version"}
            out = h(args)
            return {"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out}
        except ToolError as e:
            return {"content": [{"type": "text", "text": str(e)}], "structuredContent": e.payload(),
                    "isError": True}
        except Exception as e:  # noqa: BLE001
            log.exception("tool %s failed", name)
            err = ToolError(-32603, f"{name} failed: {e}", retryable=True)
            return {"content": [{"type": "text", "text": str(err)}], "structuredContent": err.payload(),
                    "isError": True}


def run_stdio_bridge() -> int:
    """stdio <-> HTTP bridge for MCP clients without Streamable HTTP support.
    Re-reads the gateway port for every message."""
    session: Optional[str] = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        port = read_gateway_port()
        if port is None:
            if isinstance(msg, dict) and msg.get("id") is not None:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "error": {
                    "code": -32603, "message": f"{APP_NAME} is not running (no gateway.json)",
                    "data": {"retryable": True}}}) + "\n")
                sys.stdout.flush()
            continue
        req = urllib.request.Request(f"http://127.0.0.1:{port}/gateway", data=line.encode(),
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/json, text/event-stream",
                                              **({"Mcp-Session-Id": session} if session else {})})
        try:
            with urllib.request.urlopen(req, timeout=330) as r:
                sid = r.headers.get("Mcp-Session-Id")
                if sid:
                    session = sid
                body = r.read()
                if body:
                    sys.stdout.write(body.decode() + "\n")
                    sys.stdout.flush()
        except Exception as e:  # noqa: BLE001
            if isinstance(msg, dict) and msg.get("id") is not None:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "error": {
                    "code": -32603, "message": f"gateway unreachable: {e}", "data": {"retryable": True}}}) + "\n")
                sys.stdout.flush()
    return 0


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0
