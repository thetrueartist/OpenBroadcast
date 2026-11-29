# Test data

`vctk_clean_48k.wav`: 14.3 s of clean 48 kHz mono speech, four utterances from speakers p247 and
p334, concatenated with short pauses and peak-normalised to -6 dBFS.

Source: *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit* (version
0.92), Centre for Speech Technology Research, University of Edinburgh. Licensed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Excerpted and
concatenated for this project; no other changes.

It is the clean reference for `compat/quality.py`: noise is added at a known SNR, NVIDIA's denoiser
processes the mixture, and the output is scored against this signal.
