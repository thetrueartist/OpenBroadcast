"""Train the dereverberation model.

    python train.py --data /path/to/vctk_parquet_dir --out runs/dereverb --minutes 120

Runs on CPU or GPU (``--device cuda``/``dml`` via torch-directml if installed).
Writes checkpoints and a ``best.pt`` chosen by validation SI-SDR improvement.
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Mixer, load_vctk, split_speakers  # noqa: E402
from model import Trainer, count_params  # noqa: E402


def sisdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    e = est - a * ref
    return 10 * math.log10((np.dot(a * ref, a * ref) + 1e-12) / (np.dot(e, e) + 1e-12))


@torch.no_grad()
def validate(model: Trainer, val_set) -> float:
    """Mean SI-SDR gain (dB) of the full streaming reconstruction on held-out speakers."""
    from common import HOP, LOOKAHEAD, N_FFT
    win = model.fe.window.numpy()
    gains = []
    for rev, tgt in val_set:
        x = torch.from_numpy(rev)[None]
        X = model.fe.stft(x)
        g, _ = model.net(model.fe.features(X))
        G = g[..., model.fe.band_idx][0, LOOKAHEAD:].numpy()
        Xd = X[0, :-LOOKAHEAD].numpy() if LOOKAHEAD else X[0].numpy()
        Y = Xd * G
        out = np.zeros(len(rev) + N_FFT, np.float32)
        for t in range(Y.shape[0]):
            fr = np.fft.irfft(Y[t], N_FFT) * N_FFT * win
            out[t * HOP:t * HOP + N_FFT] += fr
        # frame t covers [t*HOP-HOP, t*HOP+HOP) -> output delayed by HOP
        y = out[HOP:HOP + len(rev)]
        n = min(len(y), len(tgt))
        gains.append(sisdr(tgt[:n], y[:n]) - sisdr(tgt[:n], rev[:n]))
    return float(np.mean(gains))


def producer(mixer: Mixer, q: queue.Queue, batch: int, stop: threading.Event):
    while not stop.is_set():
        pairs = [mixer.sample() for _ in range(batch)]
        r = torch.from_numpy(np.stack([p[0] for p in pairs]))
        t = torch.from_numpy(np.stack([p[1] for p in pairs]))
        q.put((r, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/dereverb")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-utts", type=int, default=9000)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    speakers = load_vctk(os.path.join(args.data, "*.parquet"), max_utts=args.max_utts)
    train_sp, val_sp = split_speakers(speakers)
    print(f"loaded {sum(len(v) for v in speakers.values())} utterances, {len(train_sp)} train / {len(val_sp)} val "
          f"speakers in {time.time() - t0:.0f}s", flush=True)
    vmix = Mixer(val_sp, seconds=6.0, seed=1234)
    val_set = [vmix.sample() for _ in range(24)]
    val_set = [(r, t) for r, t in val_set if np.max(np.abs(t)) > 0]

    model = Trainer()
    print("parameters:", count_params(model.net), flush=True)
    opt = torch.optim.AdamW(model.net.parameters(), lr=args.lr, weight_decay=1e-5)
    step = 0
    best = -1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        step, best = ck.get("step", 0), ck.get("best", best)

    q: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    workers = [threading.Thread(target=producer, args=(Mixer(train_sp, args.seconds, seed=s), q, args.batch, stop),
                                daemon=True) for s in range(2)]
    for w in workers:
        w.start()

    deadline = time.time() + args.minutes * 60
    total_steps_est = None
    ema = None
    t_last = time.time()
    while time.time() < deadline:
        rev, tgt = q.get()
        frac = 1.0 - max(0.0, deadline - time.time()) / (args.minutes * 60)
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        loss, _ = model(rev, tgt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
        opt.step()
        step += 1
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 50 == 0:
            dt = time.time() - t_last
            t_last = time.time()
            print(f"step {step} loss {ema:.5f} lr {lr:.2e} {50 / dt:.2f} it/s", flush=True)
        if step % 400 == 0:
            model.eval()
            v = validate(model, val_set)
            model.train()
            print(f"  val SI-SDR gain {v:+.2f} dB (best {best:+.2f})", flush=True)
            state = {"net": model.net.state_dict(), "opt": opt.state_dict(), "step": step, "best": max(best, v)}
            torch.save(state, os.path.join(args.out, "last.pt"))
            if v > best:
                best = v
                torch.save(state, os.path.join(args.out, "best.pt"))
    stop.set()
    model.eval()
    v = validate(model, val_set)
    print(f"final val SI-SDR gain {v:+.2f} dB, best {best:+.2f}", flush=True)
    state = {"net": model.net.state_dict(), "opt": opt.state_dict(), "step": step, "best": max(best, v)}
    torch.save(state, os.path.join(args.out, "last.pt"))
    if v > best:
        torch.save(state, os.path.join(args.out, "best.pt"))


if __name__ == "__main__":
    main()
