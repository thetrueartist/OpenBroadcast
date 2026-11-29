"""Export a trained checkpoint to the streaming ONNX model used by the app.

    python export.py runs/dereverb/best.pt ../../openbroadcast/assets/models/room_echo_gru.onnx
"""
from __future__ import annotations

import json
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HIDDEN, LAYERS, LOOKAHEAD, N_BANDS, NORM_ALPHA, band_widths  # noqa: E402
from model import DereverbNet  # noqa: E402


class Step(nn.Module):
    def __init__(self, net: DereverbNet):
        super().__init__()
        self.net = net

    def forward(self, feat: torch.Tensor, h: torch.Tensor):
        g, h2 = self.net(feat, h)
        return g, h2


def main(ckpt: str, out: str) -> None:
    net = DereverbNet()
    state = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(state["net"])
    net.eval()
    step = Step(net)
    feat = torch.zeros(1, 1, N_BANDS)
    h = torch.zeros(LAYERS, 1, HIDDEN)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.onnx.export(step, (feat, h), out, input_names=["feat", "h_in"], output_names=["gains", "h_out"],
                      opset_version=17, dynamo=False)
    import onnx
    m = onnx.load(out)
    meta = {"model": "openbroadcast-room-echo-gru", "bands": json.dumps(band_widths().tolist()),
            "lookahead": str(LOOKAHEAD), "norm_alpha": str(NORM_ALPHA), "hidden": str(HIDDEN),
            "layers": str(LAYERS), "val_sisdr_gain_db": f"{state.get('best', 0):.2f}", "step": str(state.get("step")),
            "training_data": "CSTR VCTK Corpus (CC BY 4.0) with synthetic rooms"}
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, out)
    print(f"exported {out} ({os.path.getsize(out) / 1e6:.2f} MB), val gain {meta['val_sisdr_gain_db']} dB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
