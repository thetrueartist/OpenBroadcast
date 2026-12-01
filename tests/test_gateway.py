import json
import urllib.request

import pytest

from openbroadcast.core.engine import Engine


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core.state import StateStore
    st = StateStore(tmp_path / "state.json", autosave=False)
    st.update_settings(gateway_enabled=True)        # the gateway is opt-in
    e = Engine(st, enable_audio=False, enable_video=False)
    e.start()
    yield e
    e.stop()


def test_gateway_is_off_on_a_new_profile(tmp_path, monkeypatch):
    """A fresh install opens no local port: the user turns the gateway on in Settings."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core.state import StateStore
    e = Engine(StateStore(tmp_path / "state.json", autosave=False), enable_audio=False, enable_video=False)
    e.start()
    try:
        assert e.gateway is None
        assert e.state.setting("gateway_enabled") is False
    finally:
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


def _post_with_origin(port, origin):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/gateway",
                                 data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode(),
                                 headers={"Content-Type": "application/json", "Origin": origin})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_browser_origins_other_than_the_gateway_itself_are_refused(gateway):
    """A web page (on the internet, or on any other local port) cannot call the gateway."""
    port = gateway.gateway.port
    assert _post_with_origin(port, "https://evil.example.com") == 403
    assert _post_with_origin(port, f"http://localhost:{port + 1}") == 403
    assert _post_with_origin(port, "http://127.0.0.1") == 403
    assert _post_with_origin(port, f"http://127.0.0.1:{port}") == 200


@pytest.mark.parametrize("field,value", [
    ("inputPath", r"\\attacker\share\clip.mp4"),
    ("inputPath", "//attacker/share/clip.mp4"),
    ("inputPath", "relative/clip.mp4"),
    ("outputFolder", r"\\attacker\share"),
    ("outputPath", r"\\attacker\share\out.mp4"),
])
def test_file_jobs_refuse_network_and_relative_paths(gateway, tmp_path, field, value):
    import numpy as np
    import soundfile as sf
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), np.zeros(4800, np.float32), 48000)
    args = {"inputPath": str(clip), "effects": [{"effectId": "noise_removal"}]}
    args[field] = value
    r = _call(gateway.gateway.port, "submit_file_processing", args)
    assert r["isError"], r
    assert any(w in json.dumps(r).lower() for w in ("unc", "absolute local path", "network"))
