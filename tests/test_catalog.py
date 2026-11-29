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
