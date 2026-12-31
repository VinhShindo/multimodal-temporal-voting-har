"""Local Flask simulator for the ESP32 watch recorder API.

Only use synthetic IMU samples to test the collector pipeline. They are not
measurements and must not be included in a research dataset.
"""
import argparse
import math
import queue
import threading
import time
from typing import Any

import requests
from flask import Flask, jsonify, request

SAMPLE_RATE_HZ = 50
SAMPLE_INTERVAL_SEC = 1.0 / SAMPLE_RATE_HZ
BATCH_SIZE = 25
QUEUE_SIZE = 1000
NO_ACTION_ID = 255


class MockWatch:
    def __init__(self, backend_url: str):
        self.backend_url = backend_url.rstrip("/")
        self.started_at = time.monotonic()
        self.lock = threading.Lock()
        self.samples_queue: queue.Queue[dict[str, Any]] = queue.Queue(QUEUE_SIZE)
        self.shutdown = threading.Event()
        self.generation = 0
        self.active = False
        self.session_id = ""
        self.current_action = NO_ACTION_ID
        self.sequence = 0
        self.samples = 0
        self.batches_sent = 0
        self.batches_failed = 0
        self.dropped = 0
        self.in_flight_generation: int | None = None
        self.in_flight_count = 0
        self._sampler = threading.Thread(
            target=self._sample_loop, name="mock-watch-sampler", daemon=True
        )
        self._sender = threading.Thread(
            target=self._send_loop, name="mock-watch-sender", daemon=True
        )
        self._sampler.start()
        self._sender.start()

    def uptime_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000) & 0xFFFFFFFF

    def status(self) -> dict[str, Any]:
        with self.lock:
            current_queue = self.samples_queue.qsize()
            if self.in_flight_generation == self.generation:
                current_queue += self.in_flight_count
            return {
                "device_id": "MOCK00000001",
                "fw": "mock-recorder-1.0",
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "accel_range_g": 4,
                "gyro_range_dps": 512,
                "battery_pct": 100,
                "active": self.active,
                "session_id": self.session_id,
                "samples": self.samples,
                "batches_sent": self.batches_sent,
                "batches_failed": self.batches_failed,
                "dropped": self.dropped,
                "queue_len": current_queue,
                "current_action": self.current_action,
                "imu_ready": True,
                "imu_calibrated": True,
                "imu_i2c_fail": 0,
                "imu_offsets": {
                    "ax_mg": 0, "ay_mg": 0,
                    "gx_mdps": 0, "gy_mdps": 0, "gz_mdps": 0,
                },
                "wifi_rssi": -35,
                "diag_uptime_ms": self.uptime_ms(),
                "synthetic_data": True,
            }

    def reset(self) -> None:
        with self.lock:
            self.generation += 1
            self.active = False
            self.session_id = ""
            self.current_action = NO_ACTION_ID
            self.sequence = 0
            self.samples = 0
            self.batches_sent = 0
            self.batches_failed = 0
            self.dropped = 0
            self.in_flight_generation = None
            self.in_flight_count = 0
            while True:
                try:
                    self.samples_queue.get_nowait()
                except queue.Empty:
                    break

    def start(self, session_id: str) -> bool:
        with self.lock:
            if self.active:
                return False
            self.generation += 1
            self.active = True
            self.session_id = session_id
            self.current_action = NO_ACTION_ID
            self.sequence = 0
            self.samples = 0
            self.batches_sent = 0
            self.batches_failed = 0
            self.dropped = 0
            return True

    def stop(self) -> None:
        with self.lock:
            self.active = False
            self.current_action = NO_ACTION_ID

    def set_action(self, action_id: int) -> None:
        with self.lock:
            self.current_action = action_id if 0 <= action_id < 20 else NO_ACTION_ID

    def _make_sample(self, seq: int, t_ms: int, action_id: int) -> dict[str, Any]:
        phase = seq * 0.11
        motion = 0.04 if action_id == NO_ACTION_ID else 0.8
        return {
            "seq": seq,
            "t_ms": t_ms,
            "ax": round(motion * math.sin(phase), 4),
            "ay": round(motion * math.cos(phase * 0.7), 4),
            "az": round(9.81 + motion * math.sin(phase * 0.4), 4),
            "gx": round(motion * 12 * math.sin(phase * 0.8), 4),
            "gy": round(motion * 10 * math.cos(phase * 0.6), 4),
            "gz": round(motion * 8 * math.sin(phase * 0.5), 4),
            "bpm": 0.0,
            "finger": 0,
            "imu_ok": 1,
        }

    def _sample_loop(self) -> None:
        next_sample = time.monotonic()
        while not self.shutdown.is_set():
            next_sample += SAMPLE_INTERVAL_SEC
            delay = next_sample - time.monotonic()
            if delay > 0:
                self.shutdown.wait(delay)
            if self.shutdown.is_set():
                break

            with self.lock:
                if not self.active:
                    next_sample = time.monotonic()
                    continue
                generation = self.generation
                session_id = self.session_id
                seq = self.sequence
                self.sequence += 1
                sample = self._make_sample(seq, self.uptime_ms(), self.current_action)
                queued = {
                    "generation": generation,
                    "session_id": session_id,
                    "sample": sample,
                }
                try:
                    self.samples_queue.put_nowait(queued)
                    self.samples += 1
                except queue.Full:
                    self.dropped += 1

    def _send_loop(self) -> None:
        batch: list[dict[str, Any]] = []
        batch_generation: int | None = None
        batch_session_id = ""

        while not self.shutdown.is_set():
            try:
                item = self.samples_queue.get(timeout=0.1)
            except queue.Empty:
                item = None

            if item is not None:
                with self.lock:
                    generation_is_current = item["generation"] == self.generation
                if generation_is_current:
                    if batch and item["generation"] != batch_generation:
                        batch = []
                    batch_generation = item["generation"]
                    batch_session_id = item["session_id"]
                    batch.append(item["sample"])

            with self.lock:
                active = self.active
                generation = self.generation
                has_more = not self.samples_queue.empty()

            should_send = bool(batch) and (
                len(batch) >= BATCH_SIZE
                or (not active and not has_more)
                or generation != batch_generation
            )
            if not should_send:
                continue

            if generation != batch_generation:
                batch = []
                batch_generation = None
                batch_session_id = ""
                continue

            payload = {"session_id": batch_session_id, "samples": batch}
            with self.lock:
                self.in_flight_generation = batch_generation
                self.in_flight_count = len(batch)
            try:
                response = requests.post(
                    f"{self.backend_url}/imu_batch",
                    json=payload,
                    timeout=3.0,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                with self.lock:
                    self.batches_failed += 1
                    still_current = batch_generation == self.generation
                    if still_current:
                        self.in_flight_generation = batch_generation
                        self.in_flight_count = len(batch)
                    else:
                        self.in_flight_generation = None
                        self.in_flight_count = 0
                if still_current:
                    print(f"[MockWatch] Không gửi được IMU tới "
                          f"{self.backend_url}/imu_batch: {exc}; sẽ thử lại.")
                    time.sleep(0.5)
                else:
                    batch = []
                    batch_generation = None
                    batch_session_id = ""
            else:
                with self.lock:
                    still_current = batch_generation == self.generation
                    if still_current:
                        self.batches_sent += 1
                    self.in_flight_generation = None
                    self.in_flight_count = 0
                batch = []
                batch_generation = None
                batch_session_id = ""

    def close(self) -> None:
        self.stop()
        self.shutdown.set()
        self._sampler.join(timeout=2)
        self._sender.join(timeout=4)


def create_app(backend_url: str = "http://127.0.0.1:5248") -> Flask:
    app = Flask(__name__)
    watch = MockWatch(backend_url)
    app.extensions["mock_watch"] = watch

    @app.get("/")
    def index():
        return jsonify({
            "service": "HAR mock watch",
            "warning": "Synthetic data only; not valid for research dataset.",
            "watch_status": "/status",
            "imu_backend": f"{watch.backend_url}/imu_batch",
        })

    @app.get("/status")
    def status():
        return jsonify(watch.status())

    @app.get("/time")
    def current_time():
        return jsonify({"millis": watch.uptime_ms()})

    @app.post("/reset_state")
    def reset_state():
        watch.reset()
        return jsonify({"status": "reset"})

    @app.post("/start_recording")
    def start_recording():
        body = request.get_json(silent=True) or {}
        session_id = str(body.get("session_id", "")).strip()
        if not session_id:
            return jsonify({"error": "missing session_id"}), 400
        if not watch.start(session_id):
            return jsonify({"error": "already recording"}), 409
        return jsonify({"status": "recording"})

    @app.post("/stop_recording")
    def stop_recording():
        watch.stop()
        return jsonify({"status": "stopped"})

    @app.post("/set_action")
    def set_action():
        body = request.get_json(silent=True) or {}
        try:
            action_id = int(body.get("action_id", NO_ACTION_ID))
        except (TypeError, ValueError):
            return jsonify({"error": "action_id must be an integer"}), 400
        watch.set_action(action_id)
        return jsonify({"status": "ok"})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default: localhost)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--backend-url", default="http://127.0.0.1:5248",
                        help="Collector IMU server URL")
    args = parser.parse_args()

    app = create_app(args.backend_url)
    watch: MockWatch = app.extensions["mock_watch"]
    print("MOCK WATCH — synthetic IMU only; do not use for research data.")
    print(f"Watch API: http://{args.host}:{args.port}")
    print(f"IMU backend: {args.backend_url.rstrip('/')}/imu_batch")
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        watch.close()


if __name__ == "__main__":
    main()
