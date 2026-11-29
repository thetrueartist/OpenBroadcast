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
