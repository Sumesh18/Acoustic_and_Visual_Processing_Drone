import argparse
import os
import sys
import threading
import time
import cv2
import numpy as np
import onnxruntime as ort
import sounddevice as sd
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_detector"))
from common import CLASSES, SR, spectrogram_u8  # exact training spectrogram

WIN_SAMPLES = 5 * SR  # rolling window; replaced by the model's own window_sec at startup
HOP_SAMPLES = SR // 2    # 0.5 s audio inference rate


def parse_args():
    p = argparse.ArgumentParser(description="EchoSight Audio -> Camera + YOLO Live Test")
    p.add_argument("--audio", default="audio_detector/out/echosight_m1_hardneg.onnx", help="Path to audio ONNX model")
    p.add_argument("--vision", default="models/echosight_vision_drone.pt", help="Path to YOLO .pt model")
    p.add_argument("--cam", type=int, default=0, help="Webcam index (default: 0)")
    p.add_argument("--audio-thresh", type=float, default=0.50, help="Drone audio wake threshold")
    p.add_argument("--vision-conf", type=float, default=0.25, help="YOLO confidence threshold")
    p.add_argument("--hold", type=float, default=5.0, help="Seconds to keep camera on after last drone audio")
    return p.parse_args()


def to_224_tensor(audio: np.ndarray) -> np.ndarray:
    """Same preprocessing as training (audio_detector/common.py): 5 s window, no gain normalisation."""
    g = spectrogram_u8(audio[-WIN_SAMPLES:].astype(np.float32)).astype(np.float32) / 255.0
    return np.repeat(g[None, None], 3, axis=1)


def main():
    args = parse_args()

    if not os.path.exists(args.audio):
        raise FileNotFoundError(f"Audio model not found: {args.audio}")
    if not os.path.exists(args.vision):
        raise FileNotFoundError(f"Vision model not found: {args.vision}")

    avail = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(args.audio, providers=providers)
    global WIN_SAMPLES
    WIN_SAMPLES = int(round(float(sess.get_modelmeta().custom_metadata_map.get("window_sec", 5.0)) * SR))  # must match training
    in_name = sess.get_inputs()[0].name
    print(f"[AUDIO]  Loaded {args.audio} | providers={sess.get_providers()} | input={sess.get_inputs()[0].shape}")

    yolo_device = 0 if torch.cuda.is_available() else "cpu"
    yolo = YOLO(args.vision)
    print(f"[VISION] Loaded {args.vision} | device={yolo_device} | classes={yolo.names}")

    state_lock = threading.Lock()
    stop_event = threading.Event()
    last_wake_ts = 0.0
    latest_audio = ("ambient_outdoor", 0.0, 0.0)

    def audio_worker():
        nonlocal last_wake_ts, latest_audio
        ring = np.zeros(WIN_SAMPLES, dtype=np.float32)
        print("\n[READY] Listening on mic (16 kHz mono). Play drone sound to wake camera. Press 'q' or Ctrl+C to quit.\n")

        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=HOP_SAMPLES) as stream:
            while not stop_event.is_set():
                data, _ = stream.read(HOP_SAMPLES)
                ring = np.roll(ring, -HOP_SAMPLES)
                ring[-HOP_SAMPLES:] = data[:, 0]

                rms = float(np.sqrt(np.mean(ring[-HOP_SAMPLES:] ** 2)))
                t0 = time.perf_counter()
                outs = sess.run(None, {in_name: to_224_tensor(ring)})
                ms = (time.perf_counter() - t0) * 1000.0

                probs = outs[0][0]
                top_idx = int(np.argmax(probs))
                top_label = CLASSES[top_idx]
                top_prob = float(probs[top_idx])
                p_drone = float(probs[0])
                wake_prob = float(outs[1].ravel()[0]) if len(outs) > 1 else p_drone
                wake_flag = bool(outs[2].ravel()[0] > 0.5) if len(outs) > 2 else False

                triggered = wake_flag or (max(p_drone, wake_prob) >= args.audio_thresh)

                with state_lock:
                    latest_audio = (top_label, top_prob, max(p_drone, wake_prob))
                    if triggered:
                        last_wake_ts = time.time()

                status = "<<< CAMERA ON (DRONE AUDIO)" if triggered else "[IDLE]"
                print(
                    f"[AUDIO] RMS={rms:.4f} | top={top_label:<18} {top_prob*100:5.1f}% | "
                    f"drone={p_drone*100:5.1f}% | {ms:4.1f} ms | {status}"
                )

    t_audio = threading.Thread(target=audio_worker, daemon=True)
    t_audio.start()

    cap = None
    win_name = "EchoSight Live (Audio -> Camera + YOLO | press q to quit)"
    last_log_ts = 0.0

    try:
        while not stop_event.is_set():
            with state_lock:
                awake = (time.time() - last_wake_ts) < args.hold
                top_label, top_prob, drone_prob = latest_audio

            if awake:
                if cap is None:
                    cap = cv2.VideoCapture(args.cam)
                    if cap.isOpened():
                        print("\n[CAMERA] >>> TURNED ON — Scanning for drones with YOLO...\n")
                    else:
                        print(f"[CAMERA] ERROR: Could not open camera index {args.cam}")
                        cap = None

                if cap is not None:
                    ok, frame = cap.read()
                    if ok:
                        res = yolo.predict(
                            frame,
                            imgsz=320,
                            conf=args.vision_conf,
                            device=yolo_device,
                            verbose=False,
                        )[0]
                        annotated = res.plot()

                        dets = [
                            (yolo.names[int(box.cls[0])], float(box.conf[0]))
                            for box in res.boxes
                        ]

                        if dets:
                            best_name, best_conf = max(dets, key=lambda d: d[1])
                            hud_color = (0, 0, 255)
                            hud_text = f"TARGET LOCKED: {best_name} ({best_conf*100:.0f}%)"
                            if time.time() - last_log_ts > 0.5:
                                det_str = ", ".join(f"{n} {c*100:.1f}%" for n, c in dets)
                                print(f"[VISION] >>> DRONE DETECTED: {det_str}")
                                last_log_ts = time.time()
                        else:
                            hud_color = (0, 255, 255)
                            hud_text = f"CAMERA ON | SCANNING... (Audio drone: {drone_prob*100:.0f}%)"

                        cv2.putText(
                            annotated, hud_text, (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, hud_color, 2
                        )
                        cv2.imshow(win_name, annotated)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break
            else:
                if cap is not None:
                    print("\n[CAMERA] <<< Audio clear — Turning camera OFF.\n")
                    cap.release()
                    cap = None
                    cv2.destroyAllWindows()
                    for _ in range(4):
                        cv2.waitKey(1)
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_event.set()
        t_audio.join(timeout=1.5)
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()