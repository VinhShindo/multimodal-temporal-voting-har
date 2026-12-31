"""
imu_server.py — HTTP server nhận batch IMU từ watch, ghi CSV.

Đồng hồ tham chiếu DUY NHẤT = đồng hồ PC (cùng đồng hồ gắn timestamp video).
Watch chỉ gửi t_ms (millis của watch) + seq; PC quy đổi:
    timestamp_utc_ms = t_ms + clock_offset_ms
(clock_offset_ms do collector đo bằng ping /time trước khi ghi).

CSV: timestamp_utc_ms,t_ms,seq,ax,ay,az,gx,gy,gz,bpm,finger,imu_ok
  - accel: m/s^2 (RAW, chưa lọc) ; gyro: deg/s (RAW, chưa trừ offset)
  - seq tăng liên tục trên watch → mất mẫu = nhảy seq (đếm vào missing_samples)
"""
import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CSV_HEADER = ["timestamp_utc_ms", "t_ms", "seq",
              "ax", "ay", "az", "gx", "gy", "gz",
              "bpm", "finger", "imu_ok"]


class ImuServer(threading.Thread):
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.port = port
        self._lock = threading.Lock()
        self._reset()

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/imu_batch":
                    self.send_response(404); self.end_headers(); return
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                try:
                    data = json.loads(body)
                except Exception as e:
                    print(f"[IMU] JSON error: {e}")
                    self.send_response(400); self.end_headers(); return
                status = outer.handle_batch(data)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": status}).encode())

            def log_message(self, *a, **k):
                pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)

    def _reset(self):
        self.session_id = None
        self.csv_file = None
        self.csv_writer = None
        self.clock_offset_ms = 0.0
        self.total_samples = 0
        self.total_batches = 0
        self.missing_samples = 0
        self.dup_samples = 0
        self.rejected_batches = 0
        self.last_seq = -1
        self.first_utc_ms = None
        self.last_utc_ms = None
        self.last_rx_time = 0.0
        self.csv_path = None

    def run(self):
        print(f"[IMU Server] Lắng nghe trên 0.0.0.0:{self.port}")
        self.httpd.serve_forever()

    # ---------- session ----------
    def begin_session(self, session_id: str, csv_path: Path,
                      clock_offset_ms: float):
        with self._lock:
            self._close_file()
            self._reset()
            csv_path = Path(csv_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            self.session_id = session_id
            self.clock_offset_ms = float(clock_offset_ms)
            self.csv_path = csv_path
            self.csv_file = open(csv_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(CSV_HEADER)
        print(f"[IMU] Ghi → {csv_path}")

    def end_session(self) -> dict:
        with self._lock:
            stats = self.stats()
            self._close_file()
            self.session_id = None   # batch muộn sẽ bị bỏ qua
            return stats

    def _close_file(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def stats(self) -> dict:
        return {
            "samples_received": self.total_samples,
            "batches_received": self.total_batches,
            "missing_samples": self.missing_samples,
            "duplicate_samples": self.dup_samples,
            "rejected_batches": self.rejected_batches,
            "first_utc_ms": self.first_utc_ms,
            "last_utc_ms": self.last_utc_ms,
            "clock_offset_ms": self.clock_offset_ms,
        }

    # ---------- nhận batch ----------
    def handle_batch(self, data: dict) -> str:
        with self._lock:
            if (self.csv_writer is None
                    or data.get("session_id") != self.session_id):
                self.rejected_batches += 1
                return "ignored"
            for s in data["samples"]:
                seq = int(s["seq"])
                if seq <= self.last_seq:          # watch gửi lại batch
                    self.dup_samples += 1
                    continue
                if self.last_seq >= 0 and seq != self.last_seq + 1:
                    self.missing_samples += seq - self.last_seq - 1
                self.last_seq = seq
                t_ms = int(s["t_ms"])
                utc = int(round(t_ms + self.clock_offset_ms))
                if self.first_utc_ms is None:
                    self.first_utc_ms = utc
                self.last_utc_ms = utc
                self.csv_writer.writerow([
                    utc, t_ms, seq,
                    s["ax"], s["ay"], s["az"],
                    s["gx"], s["gy"], s["gz"],
                    s["bpm"], s["finger"], s.get("imu_ok", 1),
                ])
                self.total_samples += 1
            self.total_batches += 1
            self.last_rx_time = time.time()
            self.csv_file.flush()
            return "ok"

    def close(self):
        self.end_session()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
