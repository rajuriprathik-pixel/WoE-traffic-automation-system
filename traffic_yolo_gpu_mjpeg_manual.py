#!/usr/bin/env python3
"""
=============================================================================
Adaptive 4-Way Traffic Light Controller
GPU-accelerated via PyTorch + CUDA
Runs ENTIRELY on PC:
- Reads 4 ESP32-CAM streams (NO PC webcam)
- Runs YOLO + counting on each stream
- Computes priority scores, lookahead, and state machine
- Sends LIGHT:/WAIT:/LCD1/LCD2 to ESP32-dev-kit (dumb bridge)

INSTALL:
pip install ultralytics opencv-python pyserial
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

RUN:
python traffic_yolo_gpu_final_download_fixed.py --model yolov8n.pt --device cuda:0 --port COM5

DEBUG (no ESP32, no GPU):
python traffic_yolo_gpu_final_download_fixed.py --model yolov8n.pt --no-serial --device cpu
=============================================================================
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import serial
import serial.tools.list_ports
import torch
from ultralytics import YOLO

import urllib.request
import threading

class MJPEGCapture:
    """
    Manual MJPEG stream parser for ESP32-CAM.
    Replaces cv2.VideoCapture for /stream endpoints to avoid
    OpenCV stall / green-frame issues with multipart/x-mixed-replace streams.
    """
    BOUNDARY_MARKER = b"--"
    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._opened = False
        self._start()

    def _start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._fetch_loop, daemon=True)
        self._thread.start()
        # Wait briefly to confirm connection
        deadline = time.perf_counter() + self.timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if self._opened:
                    return
            time.sleep(0.05)

    def _fetch_loop(self) -> None:
        while self._running:
            try:
                req = urllib.request.urlopen(self.url, timeout=self.timeout)
                self._opened = True
                buf = b""
                while self._running:
                    chunk = req.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    # Find complete JPEG: SOI ... EOI
                    s = buf.find(self.SOI)
                    e = buf.find(self.EOI, s + 2) if s != -1 else -1
                    if s != -1 and e != -1:
                        jpg = buf[s: e + 2]
                        buf = buf[e + 2:]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            with self._lock:
                                self._frame = frame
            except Exception as exc:
                print(f"[MJPEG] Stream error ({self.url}): {exc} — retrying in 2s")
                self._opened = False
                time.sleep(2.0)

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._running = False


# ============================================================
# USER CONFIG -- EDIT THESE BEFORE RUNNING
# ============================================================

# Your 4 ESP32-CAM stream URLs (one per direction)
CAMERAS = [
    "http://10.54.43.235:81/stream",  # NORTH
    "http://10.54.43.172:81/stream",  # EAST
    "http://10.54.43.224:81/stream",  # SOUTH
    "http://10.54.43.93:81/stream",   # WEST
]

# COCO class IDs for vehicles
VEHICLE_CLASSES = {2, 3, 5, 7, 67}  # car, motorcycle, bus, truck, phone

# Serial settings for ESP32-dev-kit (light   controller)
SERIAL_BAUD = 115200

# YOLO settings
DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.35
DEFAULT_IMGSZ = 640
SHOW_WINDOW = True

# Display settings
TILE_W = 640
TILE_H = 360

# Algorithm constants
MIN_GREEN_TIME = 5.0
MAX_GREEN_TIME = 20.0
DEFAULT_GREEN_TIME = 8.0
YELLOW_TIME = 2.0
ALL_RED_TIME = 1.0
WEIGHT_A = 2.0
WEIGHT_B = 1.0

# Direction metadata
DIR_NAMES = {0: "NORTH", 1: "EAST", 2: "SOUTH", 3: "WEST"}
DIR_SHORT = {0: "N", 1: "E", 2: "S", 3: "W"}
TIE_ORDER = [0, 1, 2, 3]

STATE_GREEN = "GREEN"
STATE_YELLOW = "YELLOW"
STATE_ALL_RED = "ALL_RED"


@dataclass
class FrameOutput:
    light_states: List[str]
    estimated_wait: List[float]
    current_dir: int
    state: str
    green_elapsed: float


class SerialBridge:
    def __init__(self, port: Optional[str], baud: int, enabled: bool) -> None:
        self.enabled = enabled
        self.ser: Optional[serial.Serial] = None
        if self.enabled and port:
            try:
                self.ser = serial.Serial(port, baud, timeout=1)
                print(f"[SERIAL] Opened {port} @ {baud} baud")
            except serial.SerialException as exc:
                print(f"[SERIAL] Cannot open {port}: {exc}")
                self.enabled = False
        elif self.enabled and not port:
            print("[SERIAL] No port found — continuing without serial")
            self.enabled = False

    def send(self, line: str) -> None:
        msg = line.rstrip("\n") + "\n"
        print(f" -> {msg.strip()}")
        if self.enabled and self.ser and self.ser.is_open:
            try:
                self.ser.write(msg.encode("ascii"))
            except serial.SerialException as exc:
                print(f"[SERIAL] Write error: {exc}")

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[SERIAL] Port closed")


class TrafficController:
    def __init__(self, bridge: SerialBridge) -> None:
        self.bridge = bridge
        self.state = STATE_GREEN
        self.current_dir = 0
        self.next_dir = 0
        self.state_start = time.perf_counter()
        self.green_start = time.perf_counter()

        self.vehicle_count: List[int] = [0, 0, 0, 0]
        self.wait_start: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.is_waiting: List[bool] = [False, False, False, False]
        self.estimated_wait: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.light_states: List[str] = ["RED", "RED", "RED", "RED"]
        self.light_states[0] = "GREEN"

        now = time.perf_counter()
        for d in range(1, 4):
            self.is_waiting[d] = True
            self.wait_start[d] = now

        self._push_serial()
        print("[BOOT] Controller ready — NORTH is GREEN")

    def _elapsed_wait(self, d: int, now: float) -> float:
        return max(0.0, now - self.wait_start[d]) if self.is_waiting[d] else 0.0

    def _score(self, d: int, now: float) -> float:
        if self.vehicle_count[d] == 0:
            return -1.0
        return WEIGHT_A * float(self.vehicle_count[d]) + WEIGHT_B * self._elapsed_wait(d, now)

    def _best_red_lane(self, now: float) -> int:
        best_score, best_dir = -1.0, -1
        for d in TIE_ORDER:
            if d == self.current_dir:
                continue
            s = self._score(d, now)
            if s > best_score:
                best_score, best_dir = s, d
        return best_dir

    def _active_red_count(self) -> int:
        return sum(1 for d in range(4) if d != self.current_dir and self.vehicle_count[d] > 0)

    def _start_waiting(self, d: int, now: float) -> None:
        if not self.is_waiting[d] and self.vehicle_count[d] > 0:
            self.is_waiting[d] = True
            self.wait_start[d] = now

    def _stop_waiting(self, d: int) -> None:
        self.is_waiting[d] = False
        self.wait_start[d] = 0.0

    def _calc_estimated_waits(self, now: float) -> None:
        snap_vc = self.vehicle_count[:]
        snap_wait = [self._elapsed_wait(d, now) if d != self.current_dir else 0.0 for d in range(4)]

        remaining = max(0.0, MIN_GREEN_TIME - (now - self.green_start))
        for d in range(4):
            if d != self.current_dir and snap_vc[d] > 0:
                snap_wait[d] += remaining

        sim_elapsed = remaining
        assigned = [d == self.current_dir for d in range(4)]
        result = [0.0] * 4

        for _ in range(3):
            best_s, winner = -1.0, -1
            for d in TIE_ORDER:
                if assigned[d] or snap_vc[d] == 0:
                    continue
                s = WEIGHT_A * float(snap_vc[d]) + WEIGHT_B * snap_wait[d]
                if s > best_s:
                    best_s, winner = s, d
            if winner == -1:
                break

            result[winner] = sim_elapsed
            assigned[winner] = True
            snap_wait[winner] = 0.0

            phase = YELLOW_TIME + ALL_RED_TIME + MIN_GREEN_TIME
            for d in range(4):
                if d != winner and snap_vc[d] > 0:
                    snap_wait[d] += phase
            sim_elapsed += phase

        for d in range(4):
            if snap_vc[d] == 0:
                result[d] = 0.0
        result[self.current_dir] = 0.0
        self.estimated_wait = result

    def _to_yellow(self, new_dir: int, reason: str) -> None:
        now = time.perf_counter()
        self.next_dir = new_dir
        self.state = STATE_YELLOW
        self.state_start = now
        self.light_states = ["RED"] * 4
        self.light_states[self.current_dir] = "YELLOW"
        print(f"[YELLOW] {reason} | {DIR_NAMES[self.current_dir]} -> {DIR_NAMES[new_dir]}")
        self._push_serial()

    def _activate_green(self, d: int) -> None:
        now = time.perf_counter()
        self.current_dir = d
        self.state = STATE_GREEN
        self.green_start = now
        self.state_start = now
        self.light_states = ["RED"] * 4
        self.light_states[d] = "GREEN"
        self._stop_waiting(d)
        for i in range(4):
            if i != d:
                if self.vehicle_count[i] > 0:
                    self._start_waiting(i, now)
                else:
                    self._stop_waiting(i)
        print(f"[GREEN] Now GREEN: {DIR_NAMES[d]}")
        self._push_serial()

    def _push_serial(self) -> None:
        light = "LIGHT:" + ",".join(f"{DIR_SHORT[d]}:{self.light_states[d]}" for d in range(4))
        wait = "WAIT:" + ",".join(f"{DIR_SHORT[d]}:{int(round(self.estimated_wait[d]))}" for d in range(4))
        sec = int(time.perf_counter() - self.green_start)
        lcd1 = f"LCD1:GRN:{DIR_NAMES[self.current_dir]} {sec}s"
        others = [d for d in range(4) if d != self.current_dir]
        lcd2 = "LCD2:" + " ".join(f"{DIR_SHORT[d]}~{int(round(self.estimated_wait[d]))}s" for d in others)
        for msg in [light, wait, lcd1, lcd2]:
            self.bridge.send(msg)

    def update_counts(self, counts: List[int]) -> None:
        now = time.perf_counter()
        self.vehicle_count = counts[:]
        for d in range(4):
            if d == self.current_dir:
                continue
            if counts[d] > 0:
                self._start_waiting(d, now)
            else:
                self._stop_waiting(d)

    def step(self) -> FrameOutput:
        now = time.perf_counter()

        if self.state == STATE_YELLOW:
            if now - self.state_start >= YELLOW_TIME:
                self.state = STATE_ALL_RED
                self.state_start = now
                self.light_states = ["RED"] * 4
                print("[ALL_RED] All-red pause")
                self._push_serial()
            return self._output(now)

        if self.state == STATE_ALL_RED:
            if now - self.state_start >= ALL_RED_TIME:
                self._activate_green(self.next_dir)
            return self._output(now)

        green_elapsed = now - self.green_start
        self._calc_estimated_waits(now)
        self._push_serial()

        if green_elapsed >= MAX_GREEN_TIME:
            forced = (self.current_dir + 1) % 4
            print(f"[CASE A] MAX_GREEN exceeded -> forced {DIR_NAMES[forced]}")
            self._to_yellow(forced, "Forced rotation")
            return self._output(now)

        if all(v == 0 for v in self.vehicle_count):
            if green_elapsed >= DEFAULT_GREEN_TIME:
                nxt = (self.current_dir + 1) % 4
                print(f"[CASE B] No vehicles -> cyclic {DIR_NAMES[nxt]}")
                self._to_yellow(nxt, "Cyclic default")
            else:
                print(f"[CASE B] No vehicles, holding {green_elapsed:.1f}s")
            return self._output(now)

        if green_elapsed < MIN_GREEN_TIME:
            print(f"[HOLD] MIN_GREEN not elapsed {green_elapsed:.2f}s")
            return self._output(now)

        active = self._active_red_count()
        if active == 1:
            nxt = self._best_red_lane(now)
            if nxt != -1:
                print(f"[CASE C] Single active lane -> {DIR_NAMES[nxt]}")
                self._to_yellow(nxt, "Single active lane")
            return self._output(now)

        if active > 1:
            nxt = self._best_red_lane(now)
            if nxt != -1:
                score = self._score(nxt, now)
                print(f"[CASE D] Priority winner {DIR_NAMES[nxt]} score={score:.2f}")
                self._to_yellow(nxt, f"Priority={score:.1f}")
            return self._output(now)

        print(f"[HOLD] {DIR_NAMES[self.current_dir]} optimal, continuing")
        return self._output(now)

    def _output(self, now: float) -> FrameOutput:
        return FrameOutput(
            light_states=self.light_states[:],
            estimated_wait=self.estimated_wait[:],
            current_dir=self.current_dir,
            state=self.state,
            green_elapsed=max(0.0, now - self.green_start),
        )


_LIGHT_COLOR = {
    "GREEN": (0, 230, 0),
    "YELLOW": (0, 220, 220),
    "RED": (0, 0, 230),
}


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def setup_torch(device: str) -> bool:
    if not device.startswith("cuda"):
        print("[TORCH] Running on CPU")
        return False
    if not torch.cuda.is_available():
        print("[TORCH] CUDA not available — falling back to CPU")
        return False
    idx = int(device.split(":")[-1]) if ":" in device else 0
    torch.cuda.set_device(idx)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(idx)
    total_mb = torch.cuda.get_device_properties(idx).total_memory // (1024 ** 2)
    print(f"[TORCH] GPU : {gpu_name} ({total_mb} MB VRAM)")
    print(f"[TORCH] CUDA : {torch.version.cuda}")
    print("[TORCH] cuDNN benchmark=True | TF32=True | FP16 enabled")
    return True


def gpu_warmup(model: YOLO, device: str, imgsz: int) -> None:
    print("[WARMUP] Running 3 warm-up passes...")
    dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)
    with torch.inference_mode():
        for _ in range(3):
            model.predict(source=dummy, device=device, imgsz=imgsz, verbose=False, half=device.startswith("cuda"))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    print("[WARMUP] Done")


def find_esp32_port() -> Optional[str]:
    keywords = ["cp210", "ch340", "esp32", "usb serial", "uart"]
    for p in serial.tools.list_ports.comports():
        info = f"{p.device} {p.description}".lower()
        if any(k in info for k in keywords):
            print(f"[SERIAL] Auto-detected ESP32 on {p.device}")
            return p.device
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GPU YOLO Adaptive Traffic Controller — 4 ESP32-CAM inputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to YOLO .pt weights")
    p.add_argument("--port", default=None, help="ESP32-dev-kit serial port (e.g. COM5 or /dev/ttyUSB0)")
    p.add_argument("--baud", type=int, default=SERIAL_BAUD, help="Serial baud rate")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda:0 | cuda:1 ...")
    p.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO detection confidence threshold")
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference image size")
    p.add_argument("--no-serial", action="store_true", help="Disable serial output (debug/test mode)")
    p.add_argument("--noshow", action="store_true", help="Disable video window (headless mode)")
    p.add_argument("--no-warmup", action="store_true", help="Skip GPU warmup passes")
    return p.parse_args()


def make_blank_tile(direction_idx: int, message: str) -> np.ndarray:
    tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
    cv2.putText(tile, DIR_NAMES[direction_idx], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(tile, message, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 255), 2, cv2.LINE_AA)
    return tile


def build_display_grid(last_frames: List[Optional[np.ndarray]], out: FrameOutput, counts: List[int], fps: float, device: str) -> np.ndarray:
    tiles = []
    for d in range(4):
        if last_frames[d] is not None:
            tile = cv2.resize(last_frames[d].copy(), (TILE_W, TILE_H))
        else:
            tile = make_blank_tile(d, "NO SIGNAL")

        col = _LIGHT_COLOR.get(out.light_states[d], (255, 255, 255))
        cv2.putText(tile, f"{DIR_NAMES[d]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
        cv2.putText(tile, f"LIGHT: {out.light_states[d]}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.70, col, 2, cv2.LINE_AA)
        cv2.putText(tile, f"COUNT: {counts[d]}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, f"WAIT: {int(round(out.estimated_wait[d]))}s", (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)

    top_row = np.hstack([tiles[0], tiles[1]])
    bottom_row = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top_row, bottom_row])

    h = grid.shape[0]
    cv2.putText(grid, f"STATE:{out.state} GREEN:{DIR_NAMES[out.current_dir]} elapsed:{int(out.green_elapsed)}s",
                (8, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(grid, f"FPS:{fps:5.1f} DEV:{device}",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)
    return grid


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cuda = setup_torch(device)
    use_fp16 = cuda

    serial_enabled = not args.no_serial
    serial_port = "COM5"
    bridge = SerialBridge(serial_port, args.baud, enabled=serial_enabled)

    print(f"[YOLO] Loading {args.model} ...")
    model = YOLO(args.model)
    model.to(device)
    print(f"[YOLO] Model on device: {device} | FP16={use_fp16}")

    if cuda and not args.no_warmup:
        gpu_warmup(model, device, args.imgsz)

    print("[CAMS] Opening 4 ESP32-CAM streams...")
    caps: List[Optional[cv2.VideoCapture]] = []
    for idx, url in enumerate(CAMERAS):
        cap = MJPEGCapture(url)
        if not cap.isOpened():
            print(f"[WARN] Camera {idx} ({url}) could not be opened — will retry each frame")
            caps.append(None)
        else:
            print(f"[OK] Camera {idx} ({url})")
            caps.append(cap)

    ctrl = TrafficController(bridge)
    show = SHOW_WINDOW and not args.noshow

    frame_n = 0
    t_start = time.perf_counter()
    fps_smooth = 0.0
    last_frames: List[Optional[np.ndarray]] = [None] * 4

    print("[MAIN] Running — press q in video window to quit")

    try:
        while True:
            for i, cap in enumerate(caps):
                if cap is None:
                    new_cap = MJPEGCapture(CAMERAS[i])
                    if new_cap.isOpened():
                        caps[i] = new_cap
                        print(f"[RECONNECT] Camera {i} reconnected")
                    continue

                ok, frame = cap.read()
                if ok and frame is not None:
                    last_frames[i] = frame
                else:
                    cap.release()
                    caps[i] = None
                    print(f"[WARN] Camera {i} read failed — will retry reconnect")

            if all(f is None for f in last_frames):
                time.sleep(0.05)
                continue

            frame_n += 1
            counts = [0, 0, 0, 0]

            for cam_idx, frame in enumerate(last_frames):
                if frame is None:
                    continue
                with torch.inference_mode():
                    results = model.predict(
                        source=frame,
                        conf=args.conf,
                        imgsz=args.imgsz,
                        device=device,
                        half=use_fp16,
                        verbose=False,
                    )
                result = results[0]
                per_cam_boxes = result.boxes
                if per_cam_boxes is not None:
                    for box in per_cam_boxes:
                        if int(box.cls[0].item()) in VEHICLE_CLASSES:
                            counts[cam_idx] += 1

            ctrl.update_counts(counts)
            out = ctrl.step()

            elapsed = time.perf_counter() - t_start
            inst_fps = frame_n / max(elapsed, 1e-6)
            fps_smooth = inst_fps if fps_smooth == 0.0 else 0.9 * fps_smooth + 0.1 * inst_fps

            if show:
                grid = build_display_grid(last_frames, out, counts, fps_smooth, device)
                cv2.imshow("YOLO GPU Traffic Controller - 4 Camera Grid", grid)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[MAIN] User quit")
                    break

    except KeyboardInterrupt:
        print("\n[MAIN] Keyboard interrupt")

    finally:
        for cap in caps:
            if cap is not None:
                cap.release()
        cv2.destroyAllWindows()
        bridge.close()
        if cuda:
            torch.cuda.empty_cache()
        total = max(time.perf_counter() - t_start, 1e-6)
        print(f"\n[MAIN] Done — {frame_n} frames in {total:.1f}s — avg {frame_n/total:.1f} FPS")


if __name__ == "__main__":
    main()
