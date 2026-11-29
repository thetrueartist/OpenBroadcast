# Room echo removal model

OpenBroadcast's neural room-echo removal is a small causal GRU (≈215k parameters) that predicts
64 ERB-band gains per 10 ms frame on the app's own 48 kHz STFT, with one frame (10 ms) of look-ahead.
It is trained here from scratch, so it can ship under the project's MIT licence.

* **Speech:** CSTR VCTK Corpus, 48 kHz studio recordings (CC BY 4.0, Veaux, Yamagishi & MacDonald),
  loaded from the `jspaulsen/vctk` Hugging Face mirror.
* **Rooms:** synthetic impulse responses (`rooms.py`): direct sound, sparse early reflections and a
  diffuse tail with RT60 0.2–1.3 s that decays faster at high frequencies, DRR −6…+14 dB.
* **Target:** the direct sound plus the first 50 ms of the room (removes the late reverb, keeps the
  natural early reflections). 15 % of examples are dry so clean speech passes through unchanged.
* **Loss:** power-compressed (0.3) magnitude + complex spectral MSE.

```bash
pip install torch pyarrow
python train.py --data /path/to/vctk_parquet_dir --out runs/dereverb --minutes 120
python export.py runs/dereverb/best.pt ../../openbroadcast/assets/models/room_echo_gru.onnx
```

A GPU (CUDA, or ROCm builds of PyTorch on Linux) makes much longer runs practical; longer training
and more speakers improve the model.
