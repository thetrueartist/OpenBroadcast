import json
import urllib.request

import pytest

from openbroadcast.core.engine import Engine


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core.state import StateStore
    e = Engine(StateStore(tmp_path / "state.json", autosave=False), enable_audio=False, enable_video=False)
    e.start()
    yield e
    e.stop()


def _rpc(port, method, params=None, sid=None, mid=1):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/gateway",
                                 data=json.dumps({"jsonrpc": "2.0", "id": mid, "method": method,
                                                  "params": params or {}}).encode(),
                                 headers={"Content-Type": "application/json", **({"Mcp-Session-Id": sid} if sid else {})})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read()), r.headers.get("Mcp-Session-Id")


def _call(port, name, args):
    res, _ = _rpc(port, "tools/call", {"name": name, "arguments": args})
    return res["result"]


def test_initialize_and_tools(gateway):
    port = gateway.gateway.port
    res, sid = _rpc(port, "initialize", {"protocolVersion": "2025-06-18"})
    assert res["result"]["serverInfo"]["name"] == "openbroadcast" and sid
    tools = {t["name"] for t in _rpc(port, "tools/list", sid=sid)[0]["result"]["tools"]}
    assert {"get_broadcast_state", "set_effects", "describe_effects", "submit_file_processing",
            "get_file_processing_jobs", "wait_for_processing_update", "control_file_processing_jobs",
            "list_devices", "set_active_device", "set_camera_resolution"} <= tools


def test_device_not_selected(gateway):
    r = _call(gateway.gateway.port, "set_effects", {"effects": [{"effectId": "noise_removal", "enabled": True}]})
    assert r["isError"] and r["structuredContent"]["error"]["code"] == -33201


def test_set_effects_conflict_and_file(gateway):
    gateway.device_selected = lambda s: True
    r = _call(gateway.gateway.port, "set_effects", {"effects": [
        {"effectId": "background_blur", "enabled": True, "params": {"strength": 0.75, "mode": "quality"}},
        {"effectId": "background_replace", "enabled": True},
        {"effectId": "noise_removal", "enabled": True},
        {"effectId": "studio_voice", "enabled": True, "params": {"micProfile": "full"}}]})
    sc = r["structuredContent"]
    assert sc["success"] is False
    assert sc["state"]["camera"]["background_blur"]["enabled"]
    assert {"effectId": "studio_voice", "conflictsWith": ["noise_removal"]} in sc["skipped"]
    assert any(f["effectId"] == "background_replace" and f["reason"] == "file_not_found" for f in sc["failed"])


def test_loopback_host_guard(gateway):
    port = gateway.gateway.port
    req = urllib.request.Request(f"http://127.0.0.1:{port}/gateway", data=b"{}",
                                 headers={"Content-Type": "application/json", "Host": "evil.example.com"})
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req)
    assert ei.value.code == 403


def test_describe_and_gateway_file(gateway):
    from openbroadcast.gateway.server import read_gateway_port
    assert read_gateway_port() == gateway.gateway.port
    r = _call(gateway.gateway.port, "describe_effects", {"section": "microphone"})
    assert {e["id"] for e in r["structuredContent"]["effects"]} == {"noise_removal", "room_echo_removal",
                                                                    "studio_voice"}
