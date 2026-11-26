# Echo Sight: acoustic drone detection that wakes the camera

<p align="center">
  <a href="media/EchoSight_field_animation.mp4"><img src="media/EchoSight_field_animation.gif" alt="Echo Sight field animation" width="100%"></a>
  <br><em>Field animation: acoustic detection wakes the camera, locks the target and alerts the squad. <a href="media/EchoSight_field_animation.mp4">Full video</a> · <a href="media/EchoSight_Demo.mp4">Demo video</a></em>
</p>

Echo Sight listens continuously with a microphone. It classifies every 2 seconds of audio into one of 4 classes and only turns on the camera (the optical/YOLO stage) when it hears a drone. The camera stays off the rest of the time, which saves power, bandwidth and operator attention.

| Output | Meaning |
|---|---|
| **Sound class** | `drone_buzz` · `vehicle_mechanical` · `explosion` · `ambient_outdoor` |
| **Wake** | yes/no: switch the camera on (drone probability ≥ 0.65) |

---

## Headline results

| | Starting point (5 s model) | **Echo Sight now** | Change |
|---|---|---|---|
| Class accuracy | 0.61 | **0.68–0.69** | +8 pts |
| Drone recall (camera wakes on a drone) | ~0.53 | **0.65–0.68** | +12–15 pts |
| Wake F1 | ~0.69 | **0.74–0.78** | +5–9 pts |
| False camera wakes (non-drone clips) | 3–6 of 39 | **1 of 39** | −70–80% |
| Reaction time | 5 s window | **2 s window**, update every 0.5 s | 2.5× faster |

**How accuracy is measured:**
- Every number comes from stratified 4-fold cross-validation, repeated twice, over all 56 labelled field clips.
- Each clip is scored by a model that never trained on it.
- Spread between repeats is ±0.03, and 1 clip = 1.8%.
- The valid split scores 1.0 only because those clips are in the final training set. That number is not an estimate.

---

## The problem

- **Only 56 labelled field clips** (5 s, 16 kHz): 17 `drone_buzz` and 39 non-drone (`vehicle_mechanical`, `explosion`, `ambient_outdoor`).
- Field audio is noisy and low-quality. Drones overlap with traffic, wind and explosions.
- The camera must wake on drones while **almost never** waking on anything else.

## What we built

### 1. Data: 56 clips → ~34,000 training windows
| Source | Used for | Windows |
|---|---|---|
| Own field clips | all 4 classes (weighted 2× in training) | 56 clips |
| **DADS** drone-audio dataset, all 39 shards | `drone_buzz` + "no-drone" | 15,000 drone · 3,000 no-drone |
| **FSD50K** (9,213 clips; music/thunder excluded) | `vehicle_mechanical` · `explosion` · `ambient_outdoor` | 15,791 combined with ESC-50 |
| **ESC-50** | `vehicle_mechanical` · `explosion` · `ambient_outdoor` | (included above) |
| Laptop-fan recordings | hard negatives, labelled `ambient_outdoor` (stop false wakes) | 207 |

**Augmentations that are kept:**
- drones mixed over real backgrounds at −10…+15 dB SNR
- synthetic explosion mixes
- simulated speaker → room → mic playback
- field-channel degradation (low-pass, codec holes, hiss, clicks)
- SpecAugment

### 2. Pipeline changes
- **5 s → 2 s windows.** Training uses random 2 s crops, with explosion crops centred on the blast. Live mode slides a 2 s window every 0.5 s.
- **Clip-level decision.** Per-window scores are averaged. Explosions use the peak window, because a blast is short. Wake uses the top half of the windows.
- **Live smoothing.** A silence gate, exponential smoothing, and a k-of-n wake rule with a 4 s hold.
- **Ensembles.** Each model is 3 training seeds averaged inside one ONNX file with the threshold built in. Several models are then averaged together at runtime.

### 3. Models
| Model | Pretrained on | Input | Size | CPU time / 2 s window |
|---|---|---|---|---|
| MobileNetV3-Small | ImageNet | log-mel image 224×224 | 13 MB | 4 ms |
| MobileNetV3 mn10_as (EfficientAT) | **AudioSet** | raw waveform (front end inside the model) | 59 MB | 9 ms |
| PANNs CNN14 | **AudioSet** | raw waveform (front end inside the model) | 963 MB | 65 ms |

---

## Every model tried: cross-validation results

**Phase 1: 5 s windows, MobileNetV3 (ImageNet)**

| Model / change | Accuracy | Wake F1 | Drone recall | Verdict |
|---|---|---|---|---|
| Starter-kit recipe, no external data | 0.55–0.58 | 0.57–0.68 | wakes on almost everything (14 of 39 false wakes) | baseline |
| CLAP audio-language model, zero-shot | 0.43 | 0.24 | – | rejected |
| CLAP linear probe | 0.68 | 0.58 | – | rejected (weak drone detection) |
| **MobileNetV3-Small + DADS + ESC-50** | **0.61** | 0.69 | 0.53–0.71 | first release |
| + field-channel degradation | 0.57–0.59 | 0.61–0.69 | 0.47–0.59 | kept at a lower rate |
| + real field drones as mix foreground | 0.55–0.56 | 0.62–0.63 | 0.53–0.76 | rejected |
| + laptop-fan hard negatives + explosion mixing | 0.645 | 0.69–0.73 | 0.47–0.50 | kept (false wakes 2–3) |
| **MobileNetV3-Large** (same recipe) | 0.61–0.625 | 0.645 | 0.50 | rejected: bigger, not better |

**Phase 2: 2 s windows**

| Model | Accuracy | Wake F1 | Drone recall | False wakes /39 |
|---|---|---|---|---|
| MobileNetV3-Small (ImageNet) | 0.607 | 0.75 | 0.65 | 5.5–6.5 |
| mn10_as (AudioSet), default learning rate | 0.571 | 0.65 | 0.71 | 7.5 |
| mn10_as (AudioSet), lower learning rate | 0.625 | 0.69 | 0.62 | 6.5 |
| Small + mn10_as averaged | 0.679 | – | – | – |

**Phase 3: 2 s windows + big data (DADS all shards + FSD50K)**

| Model | Accuracy | Wake F1 @0.65 | Drone recall | False wakes /39 |
|---|---|---|---|---|
| MobileNetV3-Small (ImageNet) | 0.652 | 0.733 | 0.65 | 2.0 |
| mn10_as (AudioSet) | 0.679 | 0.639 | 0.59 | 4.0 |
| **Pair: Small + mn10_as** | **0.688** | 0.738 | 0.62 | **1.0** |
| + gap/splice + pulse-train augmentation (Small) | 0.607 | – | – | 3.5 |
| + gap/splice + pulse-train augmentation (mn10_as) | 0.652 | – | – | 8.5 |
| + `vehicle_mechanical` mix 12%, explosion mix 6% (Small, 1 CV repeat) | 0.643 (`vehicle_mechanical` **0.73**) | 0.65 | 0.47 | 2.0 |
| **+ `vehicle_mechanical` mix as extra batch rows (Small, steps 900–1200, 1 CV repeat)** | **0.68** (`vehicle_mechanical` **0.70**) | **0.78** | **0.65** | **2.0** |
| PANNs CNN14 alone | 0.61–0.63 | 0.60–0.66 | 0.56–0.62 | 4.5–5.5 |
| **All three: Small + mn10_as + CNN14** | 0.68–0.70 | **0.757–0.779** | **0.65–0.68** | **1.0** |

The gap/pulse augmentations cost 0.03–0.05 accuracy, so they were rejected.

**What made the difference**
1. **Public data.** The model went from waking on everything to being precise. `explosion` accuracy rose from 0.22 to about 0.9–1.0.
2. **2 s windows.** Faster reaction and better drone recall (0.53 → 0.65).
3. **AudioSet-pretrained models plus model averaging.** Accuracy 0.61 → 0.69, and false wakes dropped to 1 of 39.
4. **What didn't help:** bigger ImageNet networks (Large), heavier augmentations, and CLAP.

---

## Deployment options
| Setup | Accuracy | Drone recall | False wakes | Size | CPU / window | Best for |
|---|---|---|---|---|---|---|
| **Pair** (Small + mn10_as) | **0.688** | 0.62 | 1/39 | 72 MB | ~13 ms | edge devices, lowest latency |
| **Three-model** (+ CNN14) | 0.68 | **0.65–0.68** | 1/39 | 1 GB | ~80 ms | laptop/base station, max detection |

Both run in real time on a laptop CPU, with the 2 s window updated every 0.5 s.

---

## Held-out external benchmark (generalisation check)

The models were retrained with whole sources held out: DADS shards 35–38, the FSD50K eval split and ESC-50 fold 5. They were then scored on those unseen recordings, 1,283 windows in total. This number is reported **separately** from field accuracy and is never mixed into it.

| Metric | Held-out external (pair) | Field CV (pair) |
|---|---|---|
| Class accuracy | **0.738** (balanced 0.770) | 0.688 |
| `drone_buzz` | 1.00 | ~0.65 |
| `vehicle_mechanical` | 0.31 | ~0.61 |
| `explosion` | 0.96 | ~1.00 |
| `ambient_outdoor` | 0.81 | ~0.56 |
| Camera wake recall | **0.997** | 0.62 |
| Wake F1 | **0.934** | 0.738 |
| False-wake rate | 4.2% | 2.6% |

| Single model, held out | Accuracy | Wake F1 | False-wake rate |
|---|---|---|---|
| MobileNetV3-Small (ImageNet) | 0.711 | 0.927 | 4.8% |
| mn10_as (AudioSet) | 0.723 | 0.863 | 9.6% |

**What it shows**
- **The detector has learned what drones sound like.** It catches 99.7% of drones it has never heard, so the field gap comes from recording conditions and more field-like data is the lever.
- **`vehicle_mechanical` is the weak class.** Held-out vehicle clips are called `ambient_outdoor` 37%, `explosion` 25% and `drone_buzz` 17% of the time. Those `drone_buzz` calls are most of the false wakes.
- **The production pair (which trained on this audio) scores almost the same:** 0.731, with `vehicle_mechanical` at 0.26. Even plain road vehicles fail (Car 0.28, Motor vehicle 0.35, about 25% called `explosion`). The cause is training balance: external vehicle audio was only about 2% of each training batch, while synthetic explosion mixes were 12%. First fix tried: a dedicated `vehicle_mechanical`-over-ambient mix (12% of each batch) with the explosion mix halved. In field CV it raised `vehicle_mechanical` from 0.59–0.61 to **0.73**, but drone recall fell from 0.65 to 0.47, so it was not shipped. **Second fix:** the same vehicle mix added as extra rows, so the field drone clips keep their batch share. At steps 900–1200 it gives accuracy 0.68 (from 0.62), `vehicle_mechanical` 0.70 (from 0.57), drone recall 0.65 and false wakes 2 of 39 (from 4.5). Drone recall fades with longer training, so the candidate model (`echosight_veh_2s.onnx`) is trained for 1,000 steps.

## Known limits and next steps
- **Weak spot:** pulse-train / engine-like drones (field clips c5_0030 and c5_0006). Public drone data is mostly hobby quadcopters.
- **`vehicle_mechanical` is the weakest class:** 0.31 on held-out external audio. Next: cleaner road-traffic / engine data plus rumble-vs-ambient hard negatives.
- **Common confusions:** `vehicle_mechanical` vs `ambient_outdoor` rumble. `explosion` is sometimes over-predicted.
- **Small evaluation set:** 56 clips, ±0.03. More labelled field recordings is the single biggest lever.
- **INT8 quantisation for edge accelerators is not solved yet.** Static INT8 breaks the model (41 of 62 class agreement). Quantisation-aware training is the next step.

---

## Repository layout
```
audio_detector/      acoustic classifier: training, export, prediction, live mic
  tools/             dataset download / hard-negative / held-out benchmark scripts
  out/               released ONNX models (Small, mn10_as, vehicle candidate, 5 s legacy)
dashboard/           FastAPI live dashboard (audio wake -> camera + YOLO)
models/              YOLO drone vision weights (echosight_vision_drone.pt)
live_demo.py         terminal demo: mic -> wake -> webcam + YOLO
docs/                pitch deck and field animation
```

## Setup
```
pip install -r requirements.txt
```
Not included (too large or third-party); download into `models/` if you need to retrain:
- `models/EfficientAT/` – https://github.com/fschmid56/EfficientAT (for mn10_as)
- `models/panns/` – PANNs CNN14 16 kHz checkpoint + `models.py`, `pytorch_utils.py` from https://github.com/qiuqiangkong/audioset_tagging_cnn
- `models/mobilenetv3/` – torchvision ImageNet weights
- `audio_detector/out/echosight_cnn14_2s.onnx` (963 MB) – regenerate with `train.py --final` + `export_onnx.py`

The labelled field dataset is not redistributed. To train/evaluate, place it as:
`audio_dataset/{train,valid,test}/*.wav`, `dataset_with_labels/{split}/labels.jsonl`, `spectrograms/{split}/*.png`.

## Quick start
```
cd audio_detector
python live_mic.py --model out/echosight_big_2s.onnx out/echosight_big_mn_2s.onnx      # live mic, pair ensemble
python predict.py  --model out/echosight_big_2s.onnx out/echosight_big_mn_2s.onnx --split test

cd ../dashboard && python server.py                                                    # dashboard
python live_demo.py                                                                    # mic -> camera + YOLO
```
Technical details are in `audio_detector/README.md`.
