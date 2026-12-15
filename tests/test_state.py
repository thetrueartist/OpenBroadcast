def test_exclusive_ui_semantics(tmp_state):
    tmp_state.set_effect("background_blur", True)
    r = tmp_state.set_effect("background_replace", True, exclusive=True)
    assert r["applied"] and r["disabled"] == ["background_blur"]
    assert not tmp_state.effect("background_blur")["enabled"]


def test_agent_skip_semantics(tmp_state):
    tmp_state.set_effect("noise_removal", True)
    r = tmp_state.set_effect("studio_voice", True, exclusive=False)
    assert not r["applied"] and r["conflictsWith"] == ["noise_removal"]


def test_params_kept_while_disabled(tmp_state):
    tmp_state.set_effect("vignette", None, {"strength": 0.9})
    assert tmp_state.effect("vignette")["strength"] == 0.9
    assert not tmp_state.effect("vignette")["enabled"]


def test_persistence(tmp_path):
    from openbroadcast.core.state import StateStore
    s = StateStore(tmp_path / "s.json", autosave=False)
    s.set_effect("auto_frame", True, {"zoom": 0.25})
    s.save()
    s2 = StateStore(tmp_path / "s.json", autosave=False)
    assert s2.effect("auto_frame") == {"enabled": True, "zoom": 0.25}


def test_live_snapshot(tmp_state):
    tmp_state.set_effect("eye_contact", True)
    tmp_state.suspend_live()
    tmp_state.set_effect("eye_contact", False)
    assert tmp_state.restore_live()
    assert tmp_state.effect("eye_contact")["enabled"]
    assert not tmp_state.restore_live()


def test_a_saved_setting_that_was_the_old_default_becomes_nvidias(tmp_path):
    """Video noise removal defaulted to 0.6 (NVIDIA's strong model) and room echo removal to 0.8;
    NVIDIA's defaults are the weak model and full strength. A saved value that is still the old
    default was never chosen and follows; a value the user set stays."""
    import json
    from openbroadcast.core.state import STATE_VERSION, StateStore
    path = tmp_path / "s.json"
    path.write_text(json.dumps({
        "version": 1,
        "camera": {"effects": {"video_noise_removal": {"enabled": True, "strength": 0.6},
                               "background_blur": {"enabled": True, "strength": 0.6}}},
        "microphone": {"effects": {"room_echo_removal": {"enabled": True, "strength": 0.8},
                                   "noise_removal": {"enabled": True, "strength": 0.8}}},
        "speaker": {"effects": {"speaker_echo_removal": {"enabled": False, "strength": 0.55}}},
    }))
    s = StateStore(path, autosave=False)
    # (and the setting that came with 1.1.25, at its default)
    assert s.effect("video_noise_removal") == {"enabled": True, "strength": 0.0, "detail": "balanced"}
    assert s.effect("room_echo_removal") == {"enabled": True, "strength": 1.0}
    assert s.effect("background_blur")["strength"] == 0.6           # 0.6 was never blur's default: the user's
    assert s.effect("noise_removal")["strength"] == 0.8             # nor 0.8 noise removal's
    assert s.effect("speaker_echo_removal")["strength"] == 0.55     # chosen: kept
    s.save()
    assert json.loads(path.read_text())["version"] == STATE_VERSION == 2
    # and once at this version nothing is changed again: 0.6 chosen now is the user's
    s.set_effect("video_noise_removal", None, {"strength": 0.6})
    s.save()
    assert StateStore(path, autosave=False).effect("video_noise_removal")["strength"] == 0.6


def test_a_new_installation_starts_with_nvidias_defaults(tmp_path):
    from openbroadcast.core.state import StateStore
    s = StateStore(tmp_path / "none.json", autosave=False)
    assert s.effect("video_noise_removal")["strength"] == 0.0
    assert s.effect("room_echo_removal")["strength"] == 1.0
