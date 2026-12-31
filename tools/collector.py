"""
collector.py — Thu 1 SESSION continuous (Video + IMU watch) theo phương án 20 subjects + ELAN.

Mỗi lần chạy = 1 session = 1 lần start/stop camera DUY NHẤT:
  START → sync event → background → 20 action instance (thứ tự random theo plan,
  xen background/transition tự nhiên) → background → END

Sau mỗi action, operator có thể chờ tùy ý để subject nghỉ/chuẩn bị action sau.
Video và IMU vẫn ghi liên tục; khoảng chờ được gán là background trong ELAN nháp.

Ví dụ:
    python tools/collector.py --watch http://192.168.0.105 \
        --subject 1 --session 1 --operator "Vinh" \
        --location "Phòng lab" --lighting "đèn trần" --floor "gạch" \
        --camera-height-m 1.5 --camera-distance-m 4.0 --camera-angle-deg 0

Thao tác operator cho MỖI instance (thời lượng do người thực hiện, KHÔNG ép cố định):
    Enter  → subject bắt đầu action      (ghi mốc start)
    Enter  → subject kết thúc action     (ghi mốc end)
    đánh giá: Enter=đạt | i=không đạt (làm lại) | d=nhầm action | n=đạt + ghi chú
    chuẩn bị action tiếp theo thoải mái; Enter chỉ bắt đầu action khi subject sẵn sàng
Mốc bấm phím chỉ là NHÁP — ground truth = ELAN (xem *_draft.eaf).
"""
import argparse
import atexit
import csv
import json
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests

from actions import (ACTIONS, NO_ACTION_ID, PROPS, SESSION_GROUP,
                     REPS_PER_ACTION, get_by_id, session_actions)
from elan_draft import write_draft_eaf
from generate_action_plan import FIELDS as PLAN_FIELDS, plan_rows
from imu_server import ImuServer

ANN_FIELDS = ["subject_id", "session_id", "instance_id", "class_id",
              "class_name", "group", "rep", "take_id", "start_ms", "end_ms",
              "duration_ms", "status", "notes", "start_utc_ms", "end_utc_ms"]
LOG_FIELDS = ["subject_id", "session_id", "sequence_index", "action_id",
              "action_name", "expected_rep", "take_id", "status", "reason",
              "expected_action", "performed_action", "protocol_deviation",
              "notes", "take_label", "start_ms", "end_ms",
              "start_utc_ms", "end_utc_ms"]
MIN_ACTION_DURATION_MS = 100


class TeeStream:
    def __init__(self, console, log_file, lock, secrets=()):
        self.console = console
        self.log_file = log_file
        self.lock = lock
        self.secrets = tuple(secret for secret in secrets if secret)
        self.encoding = getattr(console, "encoding", None)
        self.errors = getattr(console, "errors", None)

    def write(self, text):
        safe_text = text
        for secret in self.secrets:
            safe_text = safe_text.replace(secret, "[RTSP_URL_REDACTED]")
        with self.lock:
            written = self.console.write(text)
            self.log_file.write(safe_text)
            self.log_file.flush()
        return written

    def flush(self):
        self.console.flush()
        with self.lock:
            self.log_file.flush()

    def isatty(self):
        return self.console.isatty()

    def fileno(self):
        return self.console.fileno()


def start_session_log(path: Path, secrets=()):
    log_file = open(path, "a", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    lock = threading.Lock()
    stdout = TeeStream(original_stdout, log_file, lock, secrets)
    stderr = TeeStream(original_stderr, log_file, lock, secrets)
    sys.stdout, sys.stderr = stdout, stderr
    print(f"\n===== Collector run started: {datetime.now().astimezone().isoformat()} =====")
    print(f"[Log] Ghi log phiên thu tại: {path.resolve()}")

    def close_log():
        sys.stdout, sys.stderr = original_stdout, original_stderr
        log_file.flush()
        log_file.close()

    atexit.register(close_log)


def now_ms() -> int:
    return int(time.time() * 1000)


# ============ WATCH CLIENT ============
class WatchClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def status(self) -> dict:
        return requests.get(f"{self.base_url}/status", timeout=self.timeout).json()

    def start(self, session_id: str) -> dict:
        r = requests.post(f"{self.base_url}/start_recording",
                          json={"session_id": session_id,
                                "start_utc_ms": now_ms()},
                          timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def stop(self) -> dict:
        return requests.post(f"{self.base_url}/stop_recording",
                             timeout=self.timeout).json()

    def reset(self) -> dict:
        return requests.post(f"{self.base_url}/reset_state",
                             timeout=self.timeout).json()

    def set_action(self, action_id: int):
        """Chỉ để hiển thị trên watch — lỗi mạng không được làm hỏng session."""
        try:
            requests.post(f"{self.base_url}/set_action",
                          json={"action_id": action_id}, timeout=1.0)
        except Exception:
            pass

    def set_action_async(self, action_id: int):
        threading.Thread(target=self.set_action, args=(action_id,),
                         daemon=True).start()

    def sync_clock(self, n: int = 15) -> dict:
        """Ước lượng offset: pc_utc_ms = watch_millis + offset (lấy mẫu RTT nhỏ nhất)."""
        best = None
        for _ in range(n):
            t0 = time.time()
            try:
                wm = requests.get(f"{self.base_url}/time",
                                  timeout=self.timeout).json()["millis"]
            except Exception:
                continue
            t1 = time.time()
            rtt = (t1 - t0) * 1000.0
            off = (t0 + t1) / 2 * 1000.0 - wm
            if best is None or rtt < best["rtt_ms"]:
                best = {"offset_ms": off, "rtt_ms": rtt}
            time.sleep(0.05)
        if best is None:
            raise RuntimeError("Không đo được clock offset (watch không trả /time)")
        return best


# ============ CAMERA ============
CAMERA_BACKENDS = {
    "dshow": ("DirectShow", cv2.CAP_DSHOW),
    "msmf": ("Media Foundation", cv2.CAP_MSMF),
    "any": ("OpenCV auto", cv2.CAP_ANY),
}
if hasattr(cv2, "CAP_V4L2"):
    CAMERA_BACKENDS["v4l2"] = ("V4L2", cv2.CAP_V4L2)


def open_camera(cam_index: int, width: int, height: int, target_fps: int,
                codec: str = "MJPG", backend_name: str = "auto"):
    if backend_name == "auto":
        preferred = "dshow" if platform.system() == "Windows" else "v4l2"
        candidates = [preferred, "any"]
    else:
        candidates = [backend_name]

    cap = None
    selected_backend = None
    for candidate in candidates:
        label, backend_id = CAMERA_BACKENDS[candidate]
        print(f"[Camera] Đang mở index={cam_index} bằng {label}...")
        candidate_cap = cv2.VideoCapture(cam_index, backend_id)
        if candidate_cap.isOpened():
            cap = candidate_cap
            selected_backend = label
            break
        candidate_cap.release()
        print(f"[Camera] Không mở được bằng {label}.")
    if cap is None:
        raise RuntimeError(
            f"Không mở được camera index={cam_index} "
            f"(backend={backend_name}). Kiểm tra camera đang cắm, "
            "đóng ứng dụng khác đang sử dụng camera, hoặc thử --cam-index/--camera-backend."
        )
    time.sleep(0.5)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
    time.sleep(0.15)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(0.15)
    cap.set(cv2.CAP_PROP_FPS, target_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    time.sleep(0.3)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    af = cap.get(cv2.CAP_PROP_FPS)
    print(f"[Camera] Backend: {selected_backend}")
    print(f"[Camera] Yêu cầu: {width}x{height} @ {target_fps} fps, {codec}")
    print(f"[Camera] Nhận được: {aw}x{ah} @ {af:.1f} fps (driver báo)")
    return cap, aw, ah, selected_backend


def open_rtsp_camera(url: str, width: int, height: int, target_fps: int):
    params = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])

    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    except cv2.error:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Không mở được camera RTSP. Kiểm tra URL, thông tin đăng nhập, "
            "quyền truy cập và kết nối mạng."
        )

    try:
        ret, frame = cap.read()
    except cv2.error as exc:
        cap.release()
        raise RuntimeError(f"Lỗi khi đọc frame đầu tiên từ camera RTSP: {exc}") from exc
    if not ret or frame is None:
        cap.release()
        raise RuntimeError(
            "Đã mở kết nối RTSP nhưng không nhận được frame đầu tiên."
        )

    source_height, source_width = frame.shape[:2]
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("[Camera] Nguồn: RTSP qua FFmpeg")
    print(f"[Camera] Luồng nguồn: {source_width}x{source_height} "
          f"@ {reported_fps:.1f} fps (camera báo)")
    print(f"[Camera] Kích thước video đầu ra: {width}x{height} "
          f"@ mục tiêu {target_fps} fps (resize trên PC nếu cần)")
    return cap, width, height, "FFmpeg (RTSP)", source_width, source_height, reported_fps


def warmup_and_measure(cap, warmup_frames: int = 30, measure_sec: float = 1.5):
    for _ in range(warmup_frames):
        cap.read()
    t0, n = time.time(), 0
    while time.time() - t0 < measure_sec:
        ret, _ = cap.read()
        if ret:
            n += 1
    el = time.time() - t0
    return n / el if el > 0 else 0


class CameraRecorder(threading.Thread):
    """Ghi video với FPS CỐ ĐỊNH theo đồng hồ thật:
    camera chậm hơn → lặp frame (dup=1); nhanh hơn → bỏ bớt.
    Nhờ vậy thời gian trong video == thời gian thật → khớp với ELAN & IMU.
    Frame đầu tiên = t0 của video (first_frame_utc_ms)."""

    def __init__(self, cap, writer, fps, frames_csv: Path,
                 preview=False, max_sec=2400, output_size=None):
        super().__init__(daemon=True)
        self.cap, self.writer, self.fps = cap, writer, fps
        self.frames_csv = frames_csv
        self.preview, self.max_sec = preview, max_sec
        self.output_size = output_size
        self.stop_event = threading.Event()
        self.started = threading.Event()
        self.first_frame_utc_ms = None
        self.last_frame_utc_ms = None
        self.written = 0
        self.captured = 0
        self.dups = 0
        self.skipped = 0
        self.read_fail = 0
        self.error = None

    def run(self):
        t0 = None
        consec_fail = 0
        try:
            with open(self.frames_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame_idx", "timestamp_utc_ms",
                            "capture_utc_ms", "dup"])
                while not self.stop_event.is_set():
                    ret, frame = self.cap.read()
                    now = time.time()
                    if not ret or frame is None:
                        self.read_fail += 1
                        consec_fail += 1
                        if consec_fail > 60:
                            self.error = "camera read() thất bại liên tục"
                            break
                        continue
                    consec_fail = 0
                    if t0 is None:
                        t0 = now
                        self.first_frame_utc_ms = int(now * 1000)
                        self.started.set()
                    if now - t0 > self.max_sec:
                        self.error = "quá --max-minutes, tự dừng"
                        break
                    self.captured += 1
                    if (
                        self.output_size
                        and (frame.shape[1], frame.shape[0]) != self.output_size
                    ):
                        frame = cv2.resize(frame, self.output_size)
                    need = int((now - t0) * self.fps) + 1 - self.written
                    if need <= 0:
                        self.skipped += 1
                    for k in range(max(0, need)):
                        self.writer.write(frame)
                        dup = 0 if k == 0 else 1
                        self.dups += dup
                        ideal = self.first_frame_utc_ms + int(
                            self.written * 1000 / self.fps)
                        w.writerow([self.written, ideal, int(now * 1000), dup])
                        self.written += 1
                    self.last_frame_utc_ms = int(now * 1000)
                    if self.preview:
                        try:
                            cv2.imshow("preview (không ảnh hưởng ghi)", frame)
                            cv2.waitKey(1)
                        except cv2.error as e:
                            print(f"\n[Camera] Cảnh báo: preview không khả dụng ({e}); "
                                  "tiếp tục ghi không preview.")
                            self.preview = False
        except Exception as e:
            self.error = repr(e)
        finally:
            self.started.set()

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)
        if self.preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error as e:
                print(f"\n[Camera] Cảnh báo: không đóng được cửa sổ preview ({e}).")


# ============ HELPERS ============
def confirm(msg: str, default_no=True) -> bool:
    a = input(f"{msg} [{'y/N' if default_no else 'Y/n'}] ").strip().lower()
    return a == "y" if default_no else a != "n"


def countdown(seconds: float, label: str):
    end = time.time() + seconds
    while True:
        rem = end - time.time()
        if rem <= 0:
            break
        print(f"\r  {label}: còn {rem:4.0f}s   ", end="", flush=True)
        time.sleep(0.25)
    print(f"\r  {label}: xong.            ")


def load_plan(plan_path: Path, subject_no: int, session_no: int, seed: int):
    sid, sess = f"subject_{subject_no:03d}", f"session_{session_no:02d}"
    rows = []
    if plan_path and plan_path.exists():
        with open(plan_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["subject_id"] == sid and r["session_id"] == sess:
                    rows.append(r)
    if not rows:
        print(f"[Plan] Không có trong {plan_path} → sinh tại chỗ (seed={seed})")
        rows = plan_rows(subject_no, session_no, seed)
    plan = [{"subject_id": r["subject_id"], "session_id": r["session_id"],
             "sequence_index": int(r["sequence_index"]),
             "action_id": int(r["action_id"]),
             "action_name": r["action_name"], "rep": int(r["rep"])}
            for r in rows]
    plan.sort(key=lambda r: r["sequence_index"])
    # Validate expected actions and repetitions for this session.
    exp = {a[0] for a in session_actions(session_no)}
    cnt = {}
    for p in plan:
        cnt[p["action_id"]] = cnt.get(p["action_id"], 0) + 1
    if set(cnt) != exp or any(v != REPS_PER_ACTION for v in cnt.values()):
        raise SystemExit(f"[LỖI] Plan sai: cần {sorted(exp)} x {REPS_PER_ACTION} rep, có {cnt}")
    return plan


class CsvAppender:
    """Ghi từng dòng + flush ngay → crash giữa chừng vẫn không mất log."""
    def __init__(self, path: Path, fields):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()
        self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def wait_imu_flush(watch, imu_server, timeout=20.0):
    t0 = time.time()
    st = {}
    while time.time() - t0 < timeout:
        try:
            st = watch.status()
        except Exception:
            time.sleep(0.5)
            continue
        if st.get("queue_len", 1) == 0 and imu_server.total_samples >= st.get("samples", 0):
            return st
        time.sleep(0.5)
    print("[IMU] ⚠️ Hết thời gian chờ flush — có thể thiếu đuôi IMU")
    return st


# ============ MAIN ============
def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", help="Địa chỉ watch, ví dụ http://192.168.0.113")
    ap.add_argument("--no-watch", action="store_true", help="Chỉ thử camera, không thu IMU")
    ap.add_argument("--subject", type=int, required=True, help="1..20")
    ap.add_argument("--session", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--out", default="data/raw", help="Thư mục lưu dữ liệu (mặc định: data/raw)")
    ap.add_argument("--plan", default="data/plans/session_action_plan.csv")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--operator", default="")
    ap.add_argument("--location", default="")
    ap.add_argument("--lighting", default="")
    ap.add_argument("--floor", default="")
    ap.add_argument("--camera-id", default="cam0", help="Tên camera ghi vào metadata")
    ap.add_argument(
        "--camera-url",
        default=os.environ.get("CAMERA_RTSP_URL"),
        help="URL RTSP; có thể đặt an toàn qua biến môi trường CAMERA_RTSP_URL",
    )
    ap.add_argument("--camera-height-m", type=float, default=None)
    ap.add_argument("--camera-distance-m", type=float, default=None)
    ap.add_argument("--camera-angle-deg", type=float, default=None)
    ap.add_argument("--wrist", choices=["left", "right"], default="left")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--imu-port", type=int, default=5248)
    ap.add_argument("--cam-index", type=int, default=None,
                    help="Index camera USB/OpenCV: 0 là camera mặc định, 1 là camera tiếp theo")
    ap.add_argument("--camera-backend", choices=["auto", *CAMERA_BACKENDS],
                    default="auto",
                    help="Backend OpenCV: auto (mặc định), dshow, msmf, any"
                    + (", v4l2" if "v4l2" in CAMERA_BACKENDS else ""))
    ap.add_argument("--bg-start-sec", type=float, default=0.0,
                    help="Background cố định trước action đầu (mặc định: 0; thời gian chờ tự nhiên vẫn được ghi)")
    ap.add_argument("--bg-end-sec", type=float, default=0.0,
                    help="Background cố định sau action cuối (mặc định: 0)")
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    if not args.no_watch and not args.watch:
        ap.error("cần --watch hoặc --no-watch")
    if args.camera_url and args.cam_index is not None:
        ap.error("chỉ dùng một trong --camera-url hoặc --cam-index")
    if not args.camera_url and args.cam_index is None:
        args.cam_index = 0
    preview = args.preview

    subject_id = f"subject_{args.subject:03d}"
    session_short = f"session_{args.session:02d}"
    session_full = f"{subject_id}_{session_short}"           # tên file
    group_name = SESSION_GROUP[args.session]

    sdir = Path(args.out) / subject_id / session_short
    d_video, d_imu = sdir / "video", sdir / "imu"
    d_meta, d_ann = sdir / "metadata", sdir / "annotation"
    video_path = d_video / f"{session_full}.mp4"
    frames_csv = d_video / f"{session_full}_frames.csv"
    imu_csv = d_imu / f"{session_full}_imu.csv"
    meta_path = d_meta / f"{session_full}_metadata.json"
    plan_copy = d_meta / f"{session_full}_plan.csv"
    log_path = sdir / f"{session_full}_action_log.csv"
    ann_draft = d_ann / f"{session_full}_annotation_draft.csv"
    eaf_draft = d_ann / f"{session_full}_draft.eaf"

    sdir.mkdir(parents=True, exist_ok=True)
    start_session_log(sdir / "log.txt", (args.camera_url,))
    if not 1 <= args.subject <= 20:
        print("[CẢNH BÁO] subject ngoài 1..20")
    if preview:
        gui_line = next(
            (line for line in cv2.getBuildInformation().splitlines()
             if line.strip().startswith("GUI:")),
            None,
        )
        if gui_line and gui_line.partition(":")[2].strip().upper() == "NONE":
            print("[Camera] Preview tắt: OpenCV hiện tại không được build với HighGUI.")
            preview = False

    if video_path.exists() or imu_csv.exists():
        raise SystemExit(f"[LỖI] {session_full} đã có dữ liệu — RAW không được ghi đè.\n"
                         f"      Nếu cần thu lại: đổi tên cả thư mục {sdir} (vd *_failed) rồi chạy lại.")
    for d in (d_video, d_imu, d_meta, d_ann):
        d.mkdir(parents=True, exist_ok=True)

    plan = load_plan(Path(args.plan), args.subject, args.session, args.seed)
    with open(plan_copy, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_FIELDS)
        w.writeheader(); w.writerows(plan)

    print("\n" + "=" * 64)
    print(f"THU THẬP DỮ LIỆU  |  {session_full}")
    print("=" * 64)
    print(f"[Phiên] Nhóm: {group_name} | Số lượt theo plan: {len(plan)}")
    print(f"[Lưu]   {sdir.resolve()}")
    print(f"[Plan]  {Path(args.plan).resolve()}")
    props = sorted({PROPS[a[0]] for a in session_actions(args.session) if a[0] in PROPS})
    print(f"[Đạo cụ] {', '.join(props) if props else 'Không cần'}")
    print("[Plan]  Thứ tự action ID: " + " ".join(f"{p['action_id']}" for p in plan))

    # ---------- 1) Camera ----------
    print("\n[1/3] KIỂM TRA CAMERA")
    camera_source_type = "rtsp" if args.camera_url else "usb"
    if args.camera_url:
        cap, aw, ah, camera_backend, source_width, source_height, source_fps = (
            open_rtsp_camera(args.camera_url, args.width, args.height, args.fps)
        )
    else:
        print(f"[Camera] Nguồn: camera index {args.cam_index} "
              f"(cấu hình bằng --cam-index; không phải đường dẫn file)")
        cap, aw, ah, camera_backend = open_camera(
            args.cam_index, args.width, args.height, args.fps, "MJPG",
            args.camera_backend,
        )
        source_width, source_height = aw, ah
        source_fps = cap.get(cv2.CAP_PROP_FPS)
    print("[Camera] Đo FPS thực, vui lòng chờ...")
    measured = warmup_and_measure(
        cap, measure_sec=5.0 if args.camera_url else 1.5
    )
    print(f"[Camera] FPS đo được: {measured:.1f}")
    if (aw, ah) != (args.width, args.height) or measured < 25:
        print(f"[CẢNH BÁO] Chưa đạt chuẩn: cần {args.width}x{args.height} và ≥25 fps.")
        print("[CẢNH BÁO] Không khuyến nghị dùng cấu hình này để thu dữ liệu chính thức.")
        if not confirm("Bạn có chắc muốn tiếp tục buổi thu này?"):
            cap.release(); return
    use_fps = max(1, min(args.fps, int(round(measured)))) if measured < args.fps else args.fps
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             use_fps, (aw, ah))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"[LỖI] Không tạo được VideoWriter {video_path}")
    print(f"[Camera] Sẵn sàng ghi: {aw}x{ah} @ {use_fps} fps")

    # ---------- 2) Watch + IMU server ----------
    watch, imu_server, watch_info, clock_pre = None, None, {}, None
    if not args.no_watch:
        print("\n[2/3] KIỂM TRA WATCH / IMU")
        print(f"[Watch] Kết nối: {args.watch}")
        imu_server = ImuServer(args.imu_port)
        imu_server.start()
        time.sleep(0.3)
        watch = WatchClient(args.watch)
        try:
            watch_info = watch.status()
            if watch_info.get("active"):
                print("[Watch] CẢNH BÁO: watch còn active từ phiên trước; "
                      "reset sẽ xóa trạng thái và hàng đợi cũ.")
            watch.reset()
            watch_info = watch.status()
            print(f"[Watch] Thiết bị: {watch_info.get('device_id', 'không rõ')} "
                  f"| firmware: {watch_info.get('fw', 'không rõ')}")
            print(f"[Watch] IMU: {'sẵn sàng' if watch_info.get('imu_ready') else 'chưa sẵn sàng'}"
                  f" | hiệu chuẩn: {'xong' if watch_info.get('imu_calibrated') else 'chưa xong'}"
                  f" | pin: {watch_info.get('battery_pct', '?')}%"
                  f" | Wi-Fi RSSI: {watch_info.get('wifi_rssi', '?')} dBm")
        except Exception as e:
            print(f"[LỖI] Không kết nối được watch tại {args.watch}: {e}")
            cap.release(); writer.release(); return
        if not watch_info.get("imu_ready"):
            print("[LỖI] IMU trên watch chưa sẵn sàng."); cap.release(); writer.release(); return
        if not watch_info.get("imu_calibrated"):
            print("[CẢNH BÁO] IMU chưa calibrate xong (giữ yên watch ~3s).")
        bat = watch_info.get("battery_pct", -1)
        if 0 <= bat < 30:
            print(f"[CẢNH BÁO] Pin watch {bat}% — nên sạc trước khi thu.")
            if not confirm("Vẫn tiếp tục?"):
                cap.release(); writer.release(); return
        clock_pre = watch.sync_clock()
        print(f"[Sync] Đồng bộ đồng hồ: RTT={clock_pre['rtt_ms']:.1f} ms")
        if clock_pre["rtt_ms"] > 80:
            print("[CẢNH BÁO] Wi-Fi phản hồi chậm (RTT >80 ms); kiểm tra lại mạng.")
    else:
        print("\n[2/3] BỎ QUA WATCH / IMU (--no-watch)")

    print("\n[3/3] SẴN SÀNG")
    print("[Chuẩn bị] Đưa subject vào khung hình; đeo watch đúng bên đã khai báo.")
    input("[Bắt đầu] Nhấn Enter để bắt đầu ghi video/session... ")

    # ---------- 3) Start ----------
    rows = []                    # mọi take
    cam = CameraRecorder(
        cap, writer, use_fps, frames_csv,
        preview=preview, max_sec=args.max_minutes * 60,
        output_size=(aw, ah),
    )
    log_w = CsvAppender(log_path, LOG_FIELDS)
    ann_w = CsvAppender(ann_draft, ANN_FIELDS)
    status_final, sync_cue_utc_ms = "completed", None
    watch_stop_info, clock_post, imu_stats = {}, None, {}
    session_start_wall = datetime.now(timezone.utc)

    try:
        if watch:
            imu_server.begin_session(session_full, imu_csv, clock_pre["offset_ms"])
            print(f"[Watch] start → {watch.start(session_full)}")   # IMU phủ trước video
        cam.start()
        cam.started.wait(timeout=10)
        if cam.first_frame_utc_ms is None:
            raise RuntimeError(f"Camera không có frame: {cam.error}")
        t0 = cam.first_frame_utc_ms
        print(f"\n[ĐANG GHI] Video và IMU đã bắt đầu. Timestamp video: {t0}")

        # ---- Sync event ----
        print("[ĐỒNG BỘ] Subject giơ tay đeo watch lên cao.")
        input("[ĐỒNG BỘ] Subject sẵn sàng? Nhấn Enter để đếm ngược... ")
        for n in (3, 2, 1):
            print(f"  {n}..."); time.sleep(1)
        sync_cue_utc_ms = now_ms()
        print("[ĐỒNG BỘ] VUNG TAY 3 LẦN NGAY BÂY GIỜ!")
        time.sleep(4)

        # Background giữa các action được ghi liên tục trong lúc operator chờ prompt.
        if args.bg_start_sec > 0:
            countdown(
                args.bg_start_sec,
                "BACKGROUND đầu (subject đứng/ngồi tự nhiên, KHÔNG làm action)",
            )

        # ---- Action loop ----
        valid_cnt = {}
        total = len(plan)
        quit_all = False
        for item in plan:
            aid, aname = item["action_id"], item["action_name"]
            take = 1
            while True:
                prop = PROPS.get(aid)
                print(f"\n[ACTION {item['sequence_index']:02d}/{total}] "
                      f"{aid:02d} {aname.upper()} "
                      f"| lần {item['rep']}/{REPS_PER_ACTION} | take {take}"
                      + (f"   🧰 {prop}" if prop else ""))
                cmd = input(
                    "  BACKGROUND / CHUẨN BỊ ACTION. "
                    "Enter=bắt đầu khi subject sẵn sàng | q=dừng session > "
                ).strip().lower()
                t_start = now_ms()
                if cmd == "q":
                    if confirm("  Kết thúc session sớm?"):
                        quit_all = True
                        break
                    continue
                if watch:
                    watch.set_action_async(aid)
                print(f"  ▶ ĐANG THỰC HIỆN {aname.upper()}...")
                input(
                    "  Subject thực hiện action; chỉ nhấn Enter khi action đã hoàn tất... "
                )
                t_end = now_ms()
                if watch:
                    watch.set_action_async(NO_ACTION_ID)
                duration_ms = t_end - t_start
                if duration_ms < MIN_ACTION_DURATION_MS:
                    accepted = input(
                        f"  [CẢNH BÁO] Action chỉ kéo dài {duration_ms} ms. "
                        "Gõ CHAPNHAN để lưu thời lượng ngắn; nhấn Enter để làm lại > "
                    ).strip().upper()
                    if accepted != "CHAPNHAN":
                        print("  ↻ Bỏ mốc quá ngắn; chuẩn bị và bắt đầu lại action này.")
                        continue
                print(f"  ■ Action đã dừng ({duration_ms / 1000:.2f}s). "
                      "Video/IMU vẫn ghi; subject có thể nghỉ và chuẩn bị.")

                status, notes, reason, performed = "valid", "", "", item
                while True:
                    c = input("  Đánh giá: Enter=đạt | i=không đạt/làm lại | "
                               "d=nhầm action | n=đạt+có ghi chú > ").strip().lower()
                    if c == "":
                        break
                    if c == "n":
                        notes = input("    Ghi chú (fast/slow/occlusion/...): ").strip()
                        break
                    if c == "i":
                        status = "invalid"
                        reason = input("    Lý do invalid: ").strip() or "invalid"
                        notes = reason
                        break
                    if c == "d":
                        try:
                            pid = int(input("    ID action THỰC TẾ subject làm (0-19): "))
                            pa = get_by_id(pid)
                            assert pa
                        except Exception:
                            print("    ID không hợp lệ."); continue
                        status = "deviation"
                        reason = f"expected {aname}, performed {pa[1]}"
                        notes = reason
                        performed = {"action_id": pa[0], "action_name": pa[1]}
                        break
                    print("    Lệnh không hợp lệ.")

                p_id, p_name = performed["action_id"], performed["action_name"]
                p_group = get_by_id(p_id)[2]
                is_dev = status == "deviation"
                rep_val = "" if is_dev else item["rep"]
                take_label = (f"{session_full}_action_{p_id:02d}"
                              f"_rep_{item['rep']:02d}_take_{take:02d}")
                s_ms, e_ms = t_start - t0, t_end - t0
                row = {
                    "subject_id": subject_id, "session_id": session_short,
                    "instance_id": f"{item['sequence_index']:03d}",
                    "class_id": p_id, "class_name": p_name, "group": p_group,
                    "rep": rep_val, "take_id": take,
                    "start_ms": s_ms, "end_ms": e_ms, "duration_ms": e_ms - s_ms,
                    "status": status, "notes": notes,
                    "start_utc_ms": t_start, "end_utc_ms": t_end,
                    # log
                    "sequence_index": item["sequence_index"],
                    "action_id": aid, "action_name": aname,
                    "expected_rep": item["rep"], "reason": reason,
                    "expected_action": aname, "performed_action": p_name,
                    "protocol_deviation": str(is_dev).lower(),
                    "take_label": take_label,
                }
                rows.append(row)
                ann_w.write(row)
                log_w.write(row)

                if status == "valid":
                    valid_cnt[aid] = valid_cnt.get(aid, 0) + 1
                    break
                take += 1            # invalid / deviation → làm lại action đã plan
                print("  ↻ Làm lại action này.")
            if quit_all:
                status_final = "aborted_early"
                break

        if status_final == "completed":
            if watch:
                watch.set_action_async(NO_ACTION_ID)
            if args.bg_end_sec > 0:
                countdown(args.bg_end_sec, "BACKGROUND cuối (không làm action)")

    except KeyboardInterrupt:
        print("\n[!] Ctrl+C — dừng session, lưu dữ liệu đã có.")
        status_final = "aborted_early"
    except Exception as e:
        print(f"\n[LỖI] {e!r} — lưu dữ liệu đã có.")
        status_final = f"error: {e!r}"
    finally:
        # Thứ tự: camera dừng trước, IMU dừng sau → IMU phủ trọn video
        print("\n[Camera] ■ DỪNG GHI")
        cam.stop()
        cap.release(); writer.release()
        if watch:
            print("[Watch] ■ DỪNG GHI")
            try:
                watch.stop()
            except Exception as e:
                print(f"[Watch] stop lỗi: {e}")
            watch_stop_info = wait_imu_flush(watch, imu_server)
            try:
                clock_post = watch.sync_clock()
                print(f"[Sync] offset cuối={clock_post['offset_ms']:.1f} ms "
                      f"(drift {clock_post['offset_ms'] - clock_pre['offset_ms']:+.1f} ms)")
            except Exception as e:
                print(f"[Sync] không đo được offset cuối: {e}")
            imu_stats = imu_server.end_session()
            imu_server.close()
        log_w.close(); ann_w.close()

        video_end_ms = (cam.last_frame_utc_ms - cam.first_frame_utc_ms) if cam.first_frame_utc_ms else 0
        try:
            write_draft_eaf(eaf_draft, f"video/{session_full}.mp4", rows, video_end_ms,
                            author=args.operator or "collector")
        except Exception as e:
            print(f"[ELAN] không tạo được draft eaf: {e}")

        real_fps = (cam.captured / ((cam.last_frame_utc_ms - cam.first_frame_utc_ms) / 1000)
                    if cam.first_frame_utc_ms and cam.last_frame_utc_ms > cam.first_frame_utc_ms else 0)
        valid_by_action = {}
        for r in rows:
            if r["status"] == "valid":
                valid_by_action[r["class_id"]] = valid_by_action.get(r["class_id"], 0) + 1
        meta = {
            "subject_id": subject_id, "session_id": session_short,
            "session_name": session_full, "group": group_name,
            "date": session_start_wall.astimezone().isoformat(timespec="seconds"),
            "operator": args.operator, "status": status_final,
            "camera": {
                "camera_id": args.camera_id, "resolution": f"{aw}x{ah}",
                "source_type": camera_source_type,
                "source_resolution": f"{source_width}x{source_height}",
                "source_fps_reported": round(source_fps, 2),
                "camera_index": args.cam_index if not args.camera_url else None,
                "backend": camera_backend,
                "fps": use_fps, "fps_requested": args.fps,
                "fps_measured_capture": round(real_fps, 2),
                "capture_codec": "MJPG" if not args.camera_url else None,
                "writer_codec": "mp4v",
                "camera_height_m": args.camera_height_m,
                "distance_m": args.camera_distance_m,
                "angle_deg": args.camera_angle_deg,
                "video_start_utc_ms": cam.first_frame_utc_ms,
                "video_end_utc_ms": cam.last_frame_utc_ms,
                "frames_written": cam.written, "frames_captured": cam.captured,
                "frames_duplicated": cam.dups, "frames_skipped": cam.skipped,
                "read_failures": cam.read_fail, "error": cam.error,
            },
            "imu": None if not watch else {
                "device_id": watch_info.get("device_id"),
                "firmware": watch_info.get("fw"),
                "sampling_rate_hz": watch_info.get("sample_rate_hz", 50),
                "accel_range_g": watch_info.get("accel_range_g"),
                "gyro_range_dps": watch_info.get("gyro_range_dps"),
                "units": {"accel": "m/s^2", "gyro": "deg/s"},
                "data": "RAW (không lọc, không trừ offset)",
                "calibration_offsets": watch_info.get("imu_offsets"),
                "battery_pct_start": watch_info.get("battery_pct"),
                "battery_pct_end": watch_stop_info.get("battery_pct"),
                "wrist": args.wrist,
                "samples_watch_queued": watch_stop_info.get("samples"),
                "samples_watch_dropped": watch_stop_info.get("dropped"),
                "batches_failed": watch_stop_info.get("batches_failed"),
                "wifi_rssi": watch_stop_info.get("wifi_rssi"),
                **imu_stats,
            },
            "sync": {
                "method": "PC clock reference (ping /time, min-RTT) + wrist_swing_x3 cue",
                "reference_clock": "PC time.time() (UTC ms)",
                "sync_timestamp": sync_cue_utc_ms,
                "clock_offset_pre": clock_pre, "clock_offset_post": clock_post,
                "drift_ms": (clock_post["offset_ms"] - clock_pre["offset_ms"])
                            if clock_pre and clock_post else None,
            },
            "environment": {"location": args.location, "lighting": args.lighting,
                            "floor": args.floor},
            "protocol": {
                "planned_instances": len(plan),
                "valid_instances": sum(valid_by_action.values()),
                "valid_by_action": valid_by_action,
                "invalid_takes": sum(r["status"] == "invalid" for r in rows),
                "deviations": sum(r["status"] == "deviation" for r in rows),
                "bg_start_sec": args.bg_start_sec, "bg_end_sec": args.bg_end_sec,
            },
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 64)
        print("KẾT THÚC PHIÊN THU")
        print("=" * 64)
        print(f"[Trạng thái] {status_final}")
        valid_total = sum(valid_by_action.values())
        print(f"[Actions]   Hợp lệ {valid_total}/{len(plan)}")
        if status_final != "completed":
            print("[LƯU Ý]    Phiên dừng trước khi hoàn tất; không dùng làm session chính thức.")
        print(f"[Camera]    {aw}x{ah} @ {use_fps} fps | đo thực {real_fps:.1f} fps "
              f"| frame {cam.written} | lặp {cam.dups}")
        print(f"[Video]     {video_path}")
        if watch:
            print(f"[IMU]       {imu_csv} | mẫu {imu_stats.get('samples_received', 0)} "
                  f"| mất {imu_stats.get('missing_samples', 0)}")
        print(f"[Metadata]  {meta_path}")
        print(f"[Action log] {log_path}")
        print(f"[ELAN nháp] {eaf_draft}")
        print(f"[QC]        python tools/verify_data.py \"{sdir}\"")


if __name__ == "__main__":
    main()
