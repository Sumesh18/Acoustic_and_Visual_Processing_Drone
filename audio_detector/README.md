# METHOD_1: MobileNetV3-Small + public data, GPU training, CV-based selection

The starter recipe (MobileNetV3-Small, ImageNet init, frozen BN, wake head plus 4-class head, threshold embedded in the ONNX), with these changes:
- **Training renders spectrograms on the GPU from raw audio**, using the exact dataset recipe (`common.py`, identical to the PNGs). This allows mixing and augmenting at the waveform level.
- **Public data:** DADS drone / no-drone clips (Hugging Face `geronimobasso/drone-audio-detection-samples`, 6 of 39 shards) and ESC-50 mapped to our classes.
- **Field-channel degradation** (`train.degrade`): random low-pass, codec-style spectral holes, hiss, and clicks make clean public audio look like the field clips.
- **Selection by repeated 4-fold CV over all 56 labelled clips** (train+valid, 2 repeats). The step count and wake threshold come from pooled out-of-fold predictions, not from the 8 valid clips.
- **Final model = 3 seeds trained on all 56 labelled clips plus external data**, averaged inside one static ONNX.

## Environment
GPU: conda env `projects` (torch 2.9.1 + CUDA 13.0) plus transformers, soundfile, onnx, onnxruntime, scikit-learn, pyarrow.
```
set PY=C:\Users\sumes\anaconda3\envs\projects\python.exe
```

## Pipeline
```
%PY% tools\probe_dads.py 3 4 12 17 20 37      # downloads DADS shards -> data\external\dads
(ESC-50 zip from GitHub, unpacked to data\external\ESC-50-master)
%PY% prepare_external.py                      # -> data\pools\*.npy (5 s, 16 kHz windows)
%PY% clap_eval.py                             # CLAP check (result: weak teacher, not used)
%PY% train.py --cv --tag <name> [options]     # repeated CV over 56 clips, curve -> runs\<name>\cv_curve.json
%PY% train.py --final --tag final --frac 0.6 0.25 0.15 --field-fg 0 --steps 1500 --seeds 3 --threshold 0.29
%PY% export_onnx.py --run runs/final --threshold 0.29     # out\echosight_m1.onnx (+ INT8 attempt)
%PY% predict.py --model out/echosight_m1.onnx --split test --out out/submission_test.jsonl
%PY% live_mic.py                              # live mic, raw + smoothed camera decision
```

## Data pools (data\pools\stats.json)
5,626 drone windows (DADS, about 7.8 h) · 3,000 DADS no-drone windows · ESC-50: 360 vehicle/mechanical, 40 fireworks (explosion), 319 ambient.

## Findings
**CLAP (teacher candidate)** on the 56 clips: zero-shot 0.43 acc / 0.24 wake F1; linear probe 0.68 / 0.58. It calls most field drones "explosion". It is weaker than the student, so it is not used.

**CV, 8 folds over 56 clips. Each "plateau" row averages the out-of-fold predictions over the late-training steps, with the threshold tuned on those pooled predictions:**

| config | acc | wake F1 (tuned thr) | drone recall | false wakes /39 | optical inactivity |
|---|---|---|---|---|---|
| no external (best early steps 300–500) | 0.58 | 0.68 @0.35 | 0.94 | 14 | 0.46 |
| + DADS/ESC | 0.58 | 0.69 @0.31 | 0.71 | 6 | 0.68 |
| + degradation | 0.57 | 0.69 @0.48 | 0.59 | 2 | 0.79 |
| **+ degradation, external share 15% (FINAL)** | **0.61** | **0.69 @0.29** | 0.71 | 6 | 0.68 |
| + field drones as mix foreground | 0.55 | 0.63 @0.10 | 0.76 | 11 | 0.57 |

Oracle optical inactivity is 0.70.
- **External data makes the model precise and balanced.** Explosion accuracy rises from 0.22 to 0.67 and ambient from 0.50 to 0.62, while false wakes fall from 14–19 to 2–6. The no-external model finds drones mostly by waking on everything.
- **Weak spot: certain field drone types** (e.g. c5_0030 and c5_0002, pulse-train / engine-like). DADS (hobby quadcopters) has nothing similar, so recall on those is low.
- The starter-kit's CV number (0.73) picked its best epoch per fold on the same fold, so it is optimistic. Under this protocol the comparable no-external run peaks around 0.61.
- Valid now scores 1.0 because valid was part of training (all 56 clips). That is not an estimate.

## Test predictions (`out/submission_test.jsonl`)
The new model wakes only on c5_0035 (p=0.89). The starter model woke on c5_0022, c5_0051 and c5_0055 instead.
These disagree on 4/6 clips, so this decision moves the score most. A CV check of averaging both approaches raised accuracy (0.64) but did not improve wake F1 or inactivity, so the submission uses METHOD_1 alone.

## INT8 / Axelera status (OPEN ISSUE)
ONNX Runtime static INT8 does **not** preserve this model: at best 41/62 class and 35/62 wake agreement with FP32. The starter model breaks the same way. Things tested:
- calibration methods (min/max, percentile, entropy)
- signed and unsigned types, reduced range
- excluding the squeeze-excite, first/last, depthwise or pointwise layers

The loss is spread across the network: these low-margin decisions don't survive 8-bit noise.
Next step: **quantization-aware fine-tuning** (fake-quant in PyTorch), then re-check with ORT and the Voyager SDK.
`out/echosight_m1_int8*.onnx` are these failed attempts. Do not use them.
