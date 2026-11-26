"""Export the final seed ensemble as ONE static ONNX (1x3x224x224, opset 17) with the CV-selected wake
threshold inside the graph; then build an INT8 (QDQ, static) copy calibrated on the 48 TRAIN spectrograms
and report FP32 vs INT8 agreement.

Outputs: class_probs [1,4] (mean of seeds), wake_prob [1,1] (mean of seeds), wake [1,1] (0/1).

python export_onnx.py --run runs/final --threshold 0.42
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

from common import CLASSES, M1, ROOT, load_split
from train import Net


class Ensemble(nn.Module):
    def __init__(self, nets, thr):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        self.register_buffer("wake_threshold", torch.tensor([thr], dtype=torch.float32))

    def forward(self, spectrogram):
        cps, wps = [], []
        for n in self.nets:
            cl, wl = n(spectrogram)
            cps.append(torch.softmax(cl, 1)); wps.append(torch.sigmoid(wl).unsqueeze(1))
        cp = torch.stack(cps).mean(0); wp = torch.stack(wps).mean(0)
        return cp, wp, (wp >= self.wake_threshold).to(torch.float32)


def png_input(path):
    g = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
    return np.repeat(g[None, None], 3, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--name", default="echosight_m1")
    ap.add_argument("--int8", action="store_true", help="also try ORT static INT8 (known to lose accuracy, see README)")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else M1 / a.run
    nets = []; win_sec = 5.0
    for p in sorted(run.glob("seed*.pt")):
        ck = torch.load(p, map_location="cpu")
        n = Net(backbone=ck.get("backbone", "small"), pretrained=False); n.load_state_dict(ck["state_dict"]); n.eval(); nets.append(n)
        win_sec = float(ck.get("win_sec", 5.0))
    model = Ensemble(nets, a.threshold).eval()
    out = M1 / "out"; out.mkdir(exist_ok=True)
    fp32 = out / f"{a.name}.onnx"
    wave = nets[0].wave_input
    dummy = torch.zeros(1, int(round(win_sec * 16000))) if wave else torch.zeros(1, 3, 224, 224)
    in_name = "waveform" if wave else "spectrogram"
    torch.onnx.export(model, dummy, str(fp32), input_names=[in_name],
                      output_names=["class_probs", "wake_prob", "wake"], opset_version=17, dynamic_axes=None,
                      dynamo=False, do_constant_folding=True)
    m = onnx.load(str(fp32))
    for k, v in {"wake_threshold": f"{a.threshold:.6f}", "classes": json.dumps(CLASSES), "n_models": str(len(nets)), "window_sec": str(win_sec),
                 "input": ("raw 16 kHz mono waveform [1, N], float32 in [-1,1]; log-mel front end inside the model" if wave else
                           "log-mel spectrogram (dataset recipe), RGB 224x224, float32 /255, NCHW")}.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    onnx.checker.check_model(m); onnx.save(m, str(fp32))
    print(f"saved {fp32} ({fp32.stat().st_size/1e6:.1f} MB, {len(nets)} models, {win_sec:g} s window, threshold {a.threshold})")
    if not a.int8 or wave:
        return

    # ---- INT8 static quantization, calibrated on the 48 train spectrograms only
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"spectrogram": png_input(r["png"])} for r in load_split("train")])

        def get_next(self):
            return next(self.it, None)

    pre = out / f"{a.name}_pre.onnx"; int8 = out / f"{a.name}_int8.onnx"
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=[n.name for n in onnx.load(str(pre)).graph.node
                                      if n.op_type in ("Softmax", "Sigmoid", "GreaterOrEqual", "Cast")])
    pre.unlink()
    s32 = ort.InferenceSession(str(fp32)); s8 = ort.InferenceSession(str(int8))
    rows = load_split("train") + load_split("valid") + load_split("test")
    agree_c = agree_w = 0; dmax = 0
    for r in rows:
        x = png_input(r["png"])
        a32, a8 = s32.run(None, {"spectrogram": x}), s8.run(None, {"spectrogram": x})
        agree_c += a32[0].argmax() == a8[0].argmax(); agree_w += a32[2][0, 0] == a8[2][0, 0]
        dmax = max(dmax, abs(float(a32[1][0, 0] - a8[1][0, 0])))
    print(f"INT8 {int8.name} ({int8.stat().st_size/1e6:.1f} MB): class agreement {agree_c}/{len(rows)}, "
          f"wake agreement {agree_w}/{len(rows)}, max |wake_prob diff| {dmax:.3f}")


if __name__ == "__main__":
    main()
