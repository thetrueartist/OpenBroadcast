import time

import numpy as np
import pytest
import soundfile as sf

from openbroadcast.files.processor import FileError, FileProcessor


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "in.wav"
    t = np.arange(48000) / 48000
    sf.write(p, (0.2 * np.sin(2 * np.pi * 220 * t) + 0.02 * np.random.default_rng(0).standard_normal(t.size)), 48000)
    return p


def _wait(fp, job, timeout=120):
    t0 = time.time()
    while job.status in ("queued", "in_progress") and time.time() - t0 < timeout:
        time.sleep(0.1)


def test_process_audio(wav, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    fp = FileProcessor()
    job = fp.submit(str(wav), [{"effectId": "room_echo_removal"}, {"effectId": "auto_frame"}],
                    output_folder=str(tmp_path / "out"))
    assert job.mediaKind == "audio" and job.skippedEffects == ["auto_frame"]
    _wait(fp, job)
    assert job.status == "completed", job.errorMessage
    data, sr = sf.read(job.outputPath)
    assert sr == 48000 and len(data) == 48000
    fp.shutdown()


def test_rejections(wav, tmp_path):
    fp = FileProcessor()
    with pytest.raises(FileError):
        fp.submit(str(tmp_path / "missing.wav"), [{"effectId": "noise_removal"}])
    with pytest.raises(FileError):
        fp.submit(str(wav), [{"effectId": "background_blur"}])  # video effect only on audio file
    with pytest.raises(FileError):
        fp.submit("relative.wav", [{"effectId": "noise_removal"}])
    fp.shutdown()


def test_order_based_conflicts():
    fp = FileProcessor()
    applied, _, skipped = fp.resolve_effects([{"effectId": "studio_voice"}, {"effectId": "noise_removal"}], "audio")
    assert applied == ["studio_voice"] and skipped == ["noise_removal"]
    fp.shutdown()


def test_pause_resume_cancel(wav, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    fp = FileProcessor()
    assert fp.pause() == "queue_paused"
    job = fp.submit(str(wav), [{"effectId": "noise_removal"}], output_folder=str(tmp_path / "o2"))
    time.sleep(0.5)
    assert job.status == "queued"
    assert fp.batch_status(fp.batch(job.batchId), fp.paused) == "paused_by_user"
    assert [j.id for j in fp.cancel([job.id])] == [job.id]
    assert job.status == "cancelled" and job.reason == "cancelled_by_user"
    assert [j.id for j in fp.retry([job.id])] == [job.id]
    assert fp.resume() == "queue_resumed"
    _wait(fp, job)
    assert job.status == "completed"
    fp.shutdown()
