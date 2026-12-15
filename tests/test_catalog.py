from openbroadcast.core import catalog

NVIDIA_23_IDS = {
    "camera": {"background_blur", "background_replace", "background_remove", "virtual_key_light", "vignette",
               "video_noise_removal", "video_super_resolution", "video_frame_generation", "eye_contact", "auto_frame"},
    "microphone": {"noise_removal", "room_echo_removal", "studio_voice"},
    "speaker": {"speaker_noise_removal", "speaker_echo_removal"},
}
CONTRACT_PARAMS = {
    "background_blur": {"strength", "mode"}, "background_replace": {"imagePath"}, "virtual_key_light": {"warmth"},
    "vignette": {"strength", "faceTracking"}, "video_super_resolution": {"outputWidth", "outputHeight", "mode"},
    "video_frame_generation": {"multiplier", "model"}, "auto_frame": {"zoom"}, "noise_removal": {"strength"},
    "room_echo_removal": {"strength"}, "studio_voice": {"micProfile"}, "speaker_noise_removal": {"strength"},
    "speaker_echo_removal": {"strength"},
}


def test_effect_ids_match_contract():
    for section, ids in NVIDIA_23_IDS.items():
        assert {e.id for e in catalog.effects_for(section)} == ids


def test_contract_params_present():
    for eid, params in CONTRACT_PARAMS.items():
        names = {p.name for p in catalog.BY_ID[eid].params}
        assert params <= names, eid


def test_studio_voice_profiles():
    assert catalog.BY_ID["studio_voice"].param("micProfile").enum == ["default", "bright", "full", "warm"]


def test_conflicts():
    assert set(catalog.conflicts_of("background_blur")) == {"background_replace", "background_remove"}
    assert "studio_voice" in catalog.conflicts_of("noise_removal")
    assert catalog.conflicts_of("vignette") == []


def test_validate_params():
    assert catalog.validate_params("noise_removal", {"strength": 3}) == {"strength": 1.0}
    assert catalog.validate_params("video_frame_generation", {"multiplier": 4}) == {"multiplier": 4}
    import pytest
    with pytest.raises(ValueError):
        catalog.validate_params("video_frame_generation", {"multiplier": 3})
    with pytest.raises(ValueError):
        catalog.validate_params("noise_removal", {"bogus": 1})


def test_speaker_effects_not_file_supported():
    assert not catalog.BY_ID["speaker_noise_removal"].file_supported


def test_defaults_are_nvidias_where_nvidia_states_one():
    """NVIDIA's Video Effects SDK guide: Denoising's strength is 0 or 1 "and the default is 0";
    BackgroundBlur's is in [0, 1] "and the default is 0.5"; GreenScreen's quality mode "is the
    default". The Audio Effects SDK's samples run every effect at intensity_ratio 1.0."""
    d = {e.id: e.defaults() for e in catalog.EFFECTS}
    assert d["video_noise_removal"]["strength"] == 0.0
    assert d["background_blur"]["strength"] == 0.5 and d["background_blur"]["mode"] == "quality"
    for audio in ("noise_removal", "room_echo_removal", "speaker_noise_removal", "speaker_echo_removal"):
        assert d[audio]["strength"] == 1.0, audio


def test_video_noise_removal_offers_nvidias_two_strengths():
    p = catalog.BY_ID["video_noise_removal"].param("strength")
    assert p.levels == ((0.0, "Low"), (1.0, "High"))
    assert p.default == p.levels[0][0]                       # the low one is NVIDIA's default
    assert p.coerce(0.3) == 0.3                              # a number in between is still accepted
    described = catalog.BY_ID["video_noise_removal"].describe()["params"][0]
    assert described["levels"] == [{"value": 0.0, "label": "Low"}, {"value": 1.0, "label": "High"}]
    assert "levels" not in catalog.BY_ID["background_blur"].describe()["params"][0]
