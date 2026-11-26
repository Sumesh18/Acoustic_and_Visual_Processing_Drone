"""EchoSight live dashboard: audio wake -> camera + YOLO, with energy accounting.

    python dashboard/server.py                      # mic + webcam 0, open http://localhost:8000
    python dashboard/server.py --file audio_detector/test_audio/explosion/field_c5_0007.wav   # demo without a mic (loops the file)
    python dashboard/server.py --cam 1 --port 8080
    python dashboard/server.py --file drone.wav --cam drone_clip.mp4                   # full demo, no hardware

Energy model (editable in the UI): the always-on audio path costs --audio-watts, the camera + YOLO path costs
--camera-watts while on. Savings are measured against a camera that is on all the time.
"""
import argparse
import asyncio
import collections
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audio_detector"))
from common import CLASSES, SR, read_audio, spectrogram_u8  # noqa: E402

HOP = SR // 2  # evaluate every 0.5 s
LABELS = {c: c for c in CLASSES}          # show the exact class names: drone_buzz, vehicle_mechanical, explosion, ambient_outdoor


CALLSIGNS = ["Alpha-1", "Alpha-2", "Alpha-3", "Bravo-1", "Bravo-2", "Bravo-3", "Charlie-1", "Charlie-2",
             "Charlie-3", "Delta-1", "Delta-2", "Delta-3"]


class TeamAlerts:
    """ATAK team notification. Builds a Cursor-on-Target (CoT) event for each alert, optionally broadcasts it on the
    ATAK SA multicast group (--cot-send), and simulates delivery/acknowledgement by the soldiers shown on the map."""

    def __init__(self, a, log):
        import math
        import random
        rng = random.Random(7)
        self.a, self.log = a, log
        self.sensor = {"lat": a.lat, "lon": a.lon, "callsign": "EchoSight-1"}
        self.soldiers = []
        for i in range(a.soldiers):                                   # evenly around the sensor, 0.8 - 2 km out
            th = 2 * math.pi * i / max(a.soldiers, 1) + rng.uniform(-0.25, 0.25)
            r = rng.uniform(800, 2000) if i % 2 else rng.uniform(1100, 1700)
            self.soldiers.append({"callsign": CALLSIGNS[i % len(CALLSIGNS)] + ("" if i < len(CALLSIGNS) else f"-{i}"),
                                  "lat": a.lat + r * math.cos(th) / 111320,
                                  "lon": a.lon + r * math.sin(th) / (111320 * math.cos(math.radians(a.lat))),
                                  "dist_m": round(r), "status": "standby", "latency_ms": None})
        self.level = None          # None | "heard" | "confirmed"
        self.sent_at = None
        self.n_alerts = 0
        self.last_cot = ""
        self.lock = threading.Lock()

    def _cot(self, level, remarks):
        from datetime import timedelta, timezone
        now = datetime.now(timezone.utc)
        f = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        typ = "a-h-A-M-F-Q" if level != "clear" else "a-n-A-M-F-Q"   # hostile (or cleared) air / military / fixed-wing UAV
        ce = 500 if level == "heard" else 150                          # position uncertainty: audio only vs. camera seen
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<event version="2.0" uid="ECHOSIGHT-THREAT-{self.n_alerts}" type="{typ}" how="m-g" '
                f'time="{f(now)}" start="{f(now)}" stale="{f(now + timedelta(minutes=2))}">\n'
                f'  <point lat="{self.sensor["lat"]:.6f}" lon="{self.sensor["lon"]:.6f}" hae="0" ce="{ce}" le="100"/>\n'
                f'  <detail>\n    <contact callsign="UAV-THREAT-{self.n_alerts}"/>\n'
                f'    <remarks>{remarks}</remarks>\n'
                f'    <link uid="ECHOSIGHT-1" type="a-f-G-E-S" relation="p-p"/>\n  </detail>\n</event>')

    def _send(self, xml):
        if not self.a.cot_send:
            return
        import socket
        host, port = self.a.cot_addr.rsplit(":", 1)
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
            s.sendto(xml.encode(), (host, int(port))); s.close()
        except OSError as e:
            self.log("atak", f"CoT send failed: {e}")

    def alert(self, level, remarks):
        """level: 'heard' (camera woke on drone audio) or 'confirmed' (drone seen on camera)."""
        import random
        with self.lock:
            if self.level == level or (self.level == "confirmed" and level == "heard"):
                return
            if self.level is None:
                self.n_alerts += 1
            self.level = level; self.sent_at = time.time()
            xml = self._cot(level, remarks); self.last_cot = xml
            for s in self.soldiers:
                s["status"] = "sending"; s["latency_ms"] = None
        self._send(xml)
        what = "Drone heard - camera on" if level == "heard" else "Drone CONFIRMED on camera"
        self.log("atak", f"ATAK alert #{self.n_alerts} broadcast to {len(self.soldiers)} soldiers: {what}")
        # simulated delivery + acknowledgement over the tactical network (60-450 ms each)
        lat = [random.uniform(60, 450) for _ in self.soldiers]
        for s, ms in zip(self.soldiers, lat):
            threading.Timer(ms / 1000, self._ack, (s, ms, level)).start()

    def _ack(self, s, ms, level):
        with self.lock:
            if self.level != level or s["status"] == "notified":
                return
            s["status"] = "notified"; s["latency_ms"] = round(ms)
            done = all(x["status"] == "notified" for x in self.soldiers)
            slowest = max(x["latency_ms"] for x in self.soldiers) if done else 0
        if done:                                                       # logged when the last soldier acknowledges
            self.log("atak", f"All {len(self.soldiers)} soldiers notified via ATAK in {slowest / 1000:.2f} s")

    def clear(self):
        with self.lock:
            if self.level is None:
                return
            self.level = None
            xml = self._cot("clear", "Area clear - no drone sound for hold period"); self.last_cot = xml
            for s in self.soldiers:
                s["status"] = "standby"
        self._send(xml)
        self.log("atak", f"All-clear sent to {len(self.soldiers)} soldiers")

    def snapshot(self):
        with self.lock:
            n = sum(s["status"] == "notified" for s in self.soldiers)
            lat = [s["latency_ms"] for s in self.soldiers if s["latency_ms"] is not None]
            return {"sensor": self.sensor, "soldiers": [dict(s) for s in self.soldiers], "level": self.level,
                    "notified": n, "total": len(self.soldiers), "max_latency_ms": max(lat) if lat else None,
                    "alerts_sent": self.n_alerts, "last_cot": self.last_cot, "network": "live multicast " + self.a.cot_addr
                    if self.a.cot_send else "simulated (use --cot-send to broadcast)"}


class Engine:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.settings = {"hold_s": a.hold, "vision_conf": a.vision_conf, "explosion_thresh": 0.6,
                         "audio_watts": a.audio_watts, "camera_watts": a.camera_watts}
        self.audio = {"label": "ambient_outdoor", "conf": 0.0, "probs": [0.0] * 4, "p_drone": 0.0, "level_db": -120.0}
        self.history = collections.deque(maxlen=120)            # (t, p_drone) for the last 60 s
        self.events = collections.deque(maxlen=200)
        self.wake_until = 0.0
        self.cam_on = False
        self.detections = []
        self.frame_jpg = None
        self.t_start = time.time()
        self.cam_on_s = 0.0
        self._last_tick = time.time()
        self._last_expl = 0.0
        self._last_seen_evt = 0.0

        self.sess = ort.InferenceSession(str(a.audio), providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.wake_thr = float(meta.get("wake_threshold", "nan"))
        # window length the model was trained on (models without the field are the original 5 s ones)
        self.win_samples = int(round(float(meta.get("window_sec", 5.0)) * SR))
        self.in_name = self.sess.get_inputs()[0].name           # "spectrogram" (image models) or "waveform"
        self.team = TeamAlerts(a, self.event)
        self.event("system", f"Started. Audio model {Path(a.audio).name}, vision model {Path(a.vision).name}")

    # ------------------------------------------------------------------ helpers
    def event(self, kind, text):
        with self.lock:
            self.events.appendleft({"t": datetime.now().strftime("%H:%M:%S"), "kind": kind, "text": text})

    def _tick_energy(self):
        now = time.time()
        with self.lock:
            if self.cam_on:
                self.cam_on_s += now - self._last_tick
            self._last_tick = now

    # ------------------------------------------------------------------ audio
    def _infer(self, window):
        if self.in_name == "waveform":
            feed = {"waveform": window.astype(np.float32)[None]}
        else:
            g = spectrogram_u8(window).astype(np.float32) / 255.0
            feed = {self.in_name: np.repeat(g[None, None], 3, 1)}
        cp, wp, wake = self.sess.run(None, feed)
        probs = cp[0].astype(float)
        i = int(probs.argmax())
        lvl = float(20 * np.log10(np.sqrt(np.mean(window ** 2)) + 1e-12))
        now = time.time()
        woke = bool(wake[0, 0] >= 0.5)
        with self.lock:
            self.audio = {"label": CLASSES[i], "conf": float(probs[i]), "probs": probs.tolist(),
                          "p_drone": float(wp[0, 0]), "level_db": lvl}
            self.history.append((now, float(wp[0, 0])))
            if woke:
                was_awake = now < self.wake_until
                self.wake_until = now + self.settings["hold_s"]
            expl_thr = self.settings["explosion_thresh"]
        if woke and not was_awake:
            self.event("drone_audio", f"Drone sound heard (p={wp[0,0]:.2f}) - camera waking")
        if CLASSES[i] == "explosion" and probs[i] >= expl_thr and now - self._last_expl > 6:
            self._last_expl = now
            self.event("explosion", f"Explosion sound ({probs[i]:.0%})")

    def _open_camera(self):
        """Webcam at the requested resolution (MJPG keeps HD at full frame rate), then a short warm-up so
        auto-exposure / focus settle before frames reach YOLO and the dashboard. Video files open as-is."""
        if isinstance(self.a.cam, str):
            return cv2.VideoCapture(self.a.cam)
        cap = cv2.VideoCapture(self.a.cam, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(self.a.cam)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.a.cam)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.a.cam_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.a.cam_height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                 # always show the newest frame
            for _ in range(self.a.cam_warmup):
                cap.read()
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not getattr(self, "_cam_res_logged", False):
                self.event("system", f"Camera resolution {w}x{h}")
                self._cam_res_logged = True
        return cap

    def audio_loop(self):
        ring = np.zeros(self.win_samples, np.float32)
        if self.a.file:                                         # demo mode: stream a file in real time, looping
            x = read_audio(self.a.file)
            x = np.concatenate([x, np.zeros(SR * 3, np.float32)])  # short silence between loops
            pos = 0
            while not self.stop.is_set():
                chunk = np.take(x, range(pos, pos + HOP), mode="wrap"); pos = (pos + HOP) % len(x)
                ring = np.roll(ring, -HOP); ring[-HOP:] = chunk
                self._infer(ring.copy())
                time.sleep(HOP / SR)
            return
        import sounddevice as sd
        q = queue.Queue()
        try:
            sd.check_input_settings(device=self.a.mic, samplerate=SR, channels=1, dtype="float32"); sr_in = SR
        except Exception:
            sr_in = int(sd.query_devices(self.a.mic, "input")["default_samplerate"])
        self.event("system", f"Listening on {sd.query_devices(self.a.mic, 'input')['name']}")
        since = 0
        with sd.InputStream(device=self.a.mic, channels=1, samplerate=sr_in, dtype="float32",
                            blocksize=int(sr_in * 0.1), callback=lambda d, f, t, s: q.put(d[:, 0].copy())):
            while not self.stop.is_set():
                try:
                    c = q.get(timeout=1)
                except queue.Empty:
                    continue
                if sr_in != SR:
                    from scipy.signal import resample_poly
                    g = np.gcd(sr_in, SR); c = resample_poly(c, SR // g, sr_in // g).astype(np.float32)
                ring = np.roll(ring, -len(c)); ring[-len(c):] = c; since += len(c)
                if since >= HOP:
                    since = 0; self._infer(ring.copy())
                    while q.qsize() > 20:
                        q.get()

    # ------------------------------------------------------------------ camera + YOLO
    def vision_loop(self):
        import torch
        from ultralytics import YOLO
        yolo = YOLO(str(self.a.vision)); dev = 0 if torch.cuda.is_available() else "cpu"
        cap = None
        while not self.stop.is_set():
            self._tick_energy()
            awake = time.time() < self.wake_until
            if awake and cap is None:
                cap = self._open_camera()
                if not cap.isOpened():
                    if not getattr(self, "_cam_err", False):
                        self.event("system", f"Could not open camera {self.a.cam} - check --cam")
                        self._cam_err = True
                    cap = None; time.sleep(2); continue
                self._cam_err = False
                cam_start = time.time()                         # detections are ignored for --vision-delay s after this
                with self.lock:
                    self.cam_on = True
                self.event("camera", "Camera ON")
                self.team.alert("heard", "Drone sound detected by EchoSight acoustic sensor. Camera activated.")
            if not awake and cap is not None:
                cap.release(); cap = None
                with self.lock:
                    self.cam_on = False; self.detections = []; self.frame_jpg = None
                self.event("camera", "Camera OFF - back to listening")
                self.team.clear()
            if cap is None:
                time.sleep(0.05); continue
            ok, frame = cap.read()
            if not ok and isinstance(self.a.cam, str):          # video file: loop it
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, frame = cap.read()
            if not ok:
                time.sleep(0.05); continue
            if time.time() - cam_start < self.a.vision_delay:   # settling period: show video, no detections yet
                dets, shown = [], frame
            else:
                res = yolo.predict(frame, imgsz=640, conf=self.settings["vision_conf"], device=dev, verbose=False)[0]
                dets = [{"name": yolo.names[int(b.cls[0])], "conf": float(b.conf[0])} for b in res.boxes]
                shown = res.plot()
            ok, jpg = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, self.a.jpeg_quality])
            with self.lock:
                self.detections = dets; self.frame_jpg = jpg.tobytes() if ok else None
            if dets and time.time() - self._last_seen_evt > 5:
                self._last_seen_evt = time.time()
                best = max(dets, key=lambda d: d["conf"])
                self.event("drone_seen", f"Drone seen on camera ({best['conf']:.0%})")
            if dets:
                best = max(dets, key=lambda d: d["conf"])
                self.team.alert("confirmed", f"Drone visually confirmed by EchoSight camera ({best['conf']:.0%}).")
        if cap is not None:
            cap.release()

    # ------------------------------------------------------------------ state for the UI
    def snapshot(self):
        self._tick_energy()
        now = time.time()
        with self.lock:
            s = dict(self.settings)
            total = max(now - self.t_start, 1e-6)
            on = self.cam_on_s
            awake = now < self.wake_until
            heard = awake
            seen = bool(self.detections)
            status = "confirmed" if (heard and seen) else "heard" if heard else "listening"
            if self.audio["label"] == "explosion" and self.audio["conf"] >= s["explosion_thresh"]:
                status = "explosion"
            e_used = (s["audio_watts"] * total + s["camera_watts"] * on) / 3600
            e_always = (s["audio_watts"] + s["camera_watts"]) * total / 3600
            return {
                "status": status,
                "audio": {**self.audio, "label_text": LABELS[self.audio["label"]],
                          "probs": [{"name": LABELS[c], "p": p} for c, p in zip(CLASSES, self.audio["probs"])]},
                "wake_threshold": self.wake_thr,
                "history": [round(p, 3) for _, p in self.history],
                "camera": {"on": self.cam_on, "hold_left": max(0.0, self.wake_until - now), "detections": self.detections},
                "energy": {"uptime_s": total, "camera_on_s": on, "camera_off_pct": 100 * (1 - on / total),
                           "used_wh": e_used, "always_on_wh": e_always,
                           "saved_pct": 100 * (1 - e_used / e_always) if e_always else 0.0},
                "events": list(self.events)[:50],
                "team": self.team.snapshot(),
                "settings": s,
            }


def build_app(engine):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, StreamingResponse

    app = FastAPI(title="EchoSight")
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

    @app.get("/")
    def index():
        return HTMLResponse(html)

    @app.get("/video.mjpg")
    def video():
        def gen():
            last = None
            while not engine.stop.is_set():
                with engine.lock:
                    f = engine.frame_jpg
                if f is not None and f is not last:
                    last = f
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
                time.sleep(0.05)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        try:
            while True:
                await sock.send_text(json.dumps(engine.snapshot()))
                try:
                    msg = await asyncio.wait_for(sock.receive_text(), timeout=0.25)
                    upd = json.loads(msg).get("settings", {})
                    with engine.lock:
                        for k, v in upd.items():
                            if k in engine.settings:
                                engine.settings[k] = float(v)
                    engine.event("system", "Settings updated: " + ", ".join(f"{k}={v}" for k, v in upd.items()))
                except asyncio.TimeoutError:
                    pass
        except WebSocketDisconnect:
            pass

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", type=Path, default=ROOT / "audio_detector" / "out" / "echosight_m1_hardneg.onnx")
    ap.add_argument("--vision", type=Path, default=ROOT / "models" / "echosight_vision_drone.pt")
    ap.add_argument("--cam", default="0", help="webcam index, or a video file to use as the camera (demo)")
    ap.add_argument("--cam-width", type=int, default=1280, help="requested webcam width (the camera picks the closest it supports)")
    ap.add_argument("--cam-height", type=int, default=720, help="requested webcam height")
    ap.add_argument("--cam-warmup", type=int, default=8, help="frames discarded after the camera turns on (lets exposure settle)")
    ap.add_argument("--vision-delay", type=float, default=1.5, help="seconds after the camera turns on before YOLO detections count")
    ap.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality of the dashboard video stream (1-100)")
    ap.add_argument("--mic", default=None, help="input device index or name")
    ap.add_argument("--file", type=Path, help="loop this audio file instead of the mic (demo mode)")
    ap.add_argument("--hold", type=float, default=5.0, help="seconds the camera stays on after the last drone sound")
    ap.add_argument("--vision-conf", type=float, default=0.35)
    ap.add_argument("--audio-watts", type=float, default=0.5, help="power of the always-on audio path")
    ap.add_argument("--camera-watts", type=float, default=4.0, help="extra power while camera + YOLO are on")
    ap.add_argument("--lat", type=float, default=46.8000, help="sensor latitude (map + CoT position)")
    ap.add_argument("--lon", type=float, default=8.2300, help="sensor longitude")
    ap.add_argument("--soldiers", type=int, default=8, help="number of (simulated) soldiers with ATAK on the map")
    ap.add_argument("--cot-send", action="store_true", help="really broadcast CoT alerts on the network (ATAK SA multicast)")
    ap.add_argument("--cot-addr", default="239.2.3.1:6969", help="CoT destination host:port (default ATAK SA multicast)")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    a.cam = int(a.cam) if str(a.cam).isdigit() else a.cam
    if a.mic is not None and str(a.mic).isdigit():
        a.mic = int(a.mic)

    eng = Engine(a)
    threading.Thread(target=eng.audio_loop, daemon=True).start()
    threading.Thread(target=eng.vision_loop, daemon=True).start()
    import uvicorn
    print(f"EchoSight dashboard -> http://{a.host}:{a.port}")
    try:
        uvicorn.run(build_app(eng), host=a.host, port=a.port, log_level="warning")
    finally:
        eng.stop.set()


if __name__ == "__main__":
    main()
