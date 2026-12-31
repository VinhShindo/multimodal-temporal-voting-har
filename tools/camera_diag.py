"""Đo độ phân giải và FPS thực của camera RTSP hoặc webcam."""
import argparse
import os
import platform
import queue
import sys
import threading
import time

import cv2

TARGET = (1280, 720)
TARGET_FPS = 30
MEASURE_SEC = 10.0
RTSP_TEST_RESOLUTIONS = [None, (1920, 1080), (1280, 720)]
DEFAULT_RTSP_URL = "rtsp://admin:Fitdnu12@192.168.161.61:554/stream1"

if platform.system() == "Windows":
    BACKENDS = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
else:
    BACKENDS = [("V4L2", cv2.CAP_V4L2), ("ANY", cv2.CAP_ANY)]

FALLBACKS = [(1920, 1080), (960, 540), (848, 480), (640, 480)]


def fourcc_str(v: int) -> str:
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))


def try_config(idx, name, bid, w, h, codec):
    print(f"\n--- {name} | {w}x{h} | {codec} ---")
    cap = cv2.VideoCapture(idx, bid)
    if not cap.isOpened():
        print("  ❌ Không mở được"); return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    time.sleep(0.3)
    aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Reported: {aw}x{ah} @ {cap.get(cv2.CAP_PROP_FPS):.1f}, "
          f"codec={fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC)))}")
    for _ in range(10):
        cap.read()
    t0, n, fails = time.time(), 0, 0
    while time.time() - t0 < MEASURE_SEC:
        ret, fr = cap.read()
        if ret and fr is not None:
            n += 1
        else:
            fails += 1
    cap.release()
    fps = n / (time.time() - t0)
    st = "✅" if fps >= 25 else ("⚠️" if fps >= 15 else "❌")
    print(f"  {st} Real FPS: {fps:.1f} (frames={n}, fails={fails})")
    return (aw, ah, fps)


def open_rtsp(url):
    params = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])

    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(
            url, cv2.CAP_FFMPEG
        )
    except cv2.error:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Không mở được luồng RTSP. Kiểm tra camera, đường dẫn stream, "
            "thông tin đăng nhập và kết nối mạng."
        )
    return cap


class LatestFrameCapture:
    """Đo cùng kiểu đọc luồng nền, chỉ giữ frame mới nhất như vison.py."""

    def __init__(self, source):
        self.cap = open_rtsp(source)
        self.frames = queue.Queue(maxsize=1)
        self.stopped = threading.Event()
        self.produced = 0
        self.reader_error = None
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        try:
            while not self.stopped.is_set():
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    break
                self.produced += 1
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.frames.put_nowait(frame)
                except queue.Full:
                    pass
        except cv2.error as exc:
            if not self.stopped.is_set():
                self.reader_error = exc
        finally:
            self.stopped.set()

    def read(self, timeout=1.0):
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            if self.reader_error is not None:
                raise RuntimeError(
                    f"Lỗi khi đọc frame từ RTSP: {self.reader_error}"
                ) from self.reader_error
            return None

    def release(self):
        self.stopped.set()
        self.cap.release()
        self.thread.join(timeout=2.0)
        if self.thread.is_alive():
            raise RuntimeError("Thread đọc RTSP không dừng sau 2 giây.")


def fps_status(fps):
    if fps >= 30:
        return "ĐẠT mục tiêu 30 FPS"
    if fps >= 25:
        return "ĐẠT ngưỡng 25 FPS, dưới mục tiêu 30"
    return "CHƯA ĐẠT ngưỡng tối thiểu 25 FPS"


def measure_direct(url, target_size):
    cap = open_rtsp(url)
    try:
        frame = None
        for _ in range(10):
            ret, frame = cap.read()
            if ret and frame is not None:
                break
        if frame is None:
            raise RuntimeError("Đã kết nối RTSP nhưng không nhận được khung hình.")

        source_height, source_width = frame.shape[:2]
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        count, fails = 0, 0
        started = time.perf_counter()
        while time.perf_counter() - started < MEASURE_SEC:
            ret, current = cap.read()
            if not ret or current is None:
                fails += 1
                continue
            if target_size is not None:
                current = cv2.resize(current, target_size)
            count += 1

        elapsed = time.perf_counter() - started
        measured_fps = count / elapsed if elapsed > 0 else 0
        output_size = target_size or (source_width, source_height)
        mode = "luồng gốc" if target_size is None else "resize cục bộ"
        print(
            f"  Đầu ra {output_size[0]}x{output_size[1]} ({mode}); "
            f"camera phát {source_width}x{source_height}"
        )
        print(f"  FPS camera báo: {reported_fps:.1f}")
        print(
            f"  FPS nhận/resize: {measured_fps:.1f} "
            f"(frames={count}, lỗi đọc={fails}) — {fps_status(measured_fps)}"
        )
    finally:
        cap.release()


def measure_latest_frame_reader(url):
    print("\n--- Kiểu VideoCapture tự xây dựng (đọc nền, giữ frame mới nhất) ---")
    camera = LatestFrameCapture(url)
    try:
        first_frame = camera.read(timeout=5.0)
        if first_frame is None:
            raise RuntimeError(
                "Reader nền không nhận được frame trong 5 giây; "
                "kiểm tra luồng RTSP hoặc kết nối."
            )
        height, width = first_frame.shape[:2]
        consumed = 1
        camera.produced = 0
        started = time.perf_counter()
        while time.perf_counter() - started < MEASURE_SEC:
            frame = camera.read(timeout=1.0)
            if frame is not None:
                consumed += 1
                height, width = frame.shape[:2]
            elif camera.stopped.is_set():
                break

        elapsed = time.perf_counter() - started
        displayed_fps = consumed / elapsed if elapsed > 0 else 0
        producer_fps = camera.produced / elapsed if elapsed > 0 else 0
        print(f"  Độ phân giải frame: {width}x{height}")
        print(
            f"  FPS reader nhận (gần với FPS vòng lặp vison.py): "
            f"{displayed_fps:.1f}"
        )
        print(f"  FPS luồng đọc nền: {producer_fps:.1f}")
        print(
            "  Lưu ý: FPS cửa sổ thực tế còn phụ thuộc thời gian xử lý ảnh "
            "và cv2.imshow/waitKey."
        )
    finally:
        camera.release()


def measure_rtsp(url):
    print("\n--- Camera IP (RTSP) ---")
    print(
        f"Đo từng cấu hình {MEASURE_SEC:.0f} giây. Resize chỉ đổi kích thước "
        "trên máy tính, không đổi luồng phát của camera."
    )
    for target_size in RTSP_TEST_RESOLUTIONS:
        label = "gốc" if target_size is None else f"{target_size[0]}x{target_size[1]}"
        print(f"\n--- Cấu hình {label} ---")
        measure_direct(url, target_size)
    measure_latest_frame_reader(url)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rtsp-url",
        default=os.environ.get("CAMERA_RTSP_URL", DEFAULT_RTSP_URL),
        help="URL RTSP (mặc định dùng camera IP đã cấu hình hoặc CAMERA_RTSP_URL)",
    )
    ap.add_argument(
        "--cam-index",
        type=int,
        help="Chẩn đoán webcam thay vì camera IP, ví dụ --cam-index 0",
    )
    args = ap.parse_args()
    print("=" * 60 + "\nCAMERA DIAGNOSTIC\n" + "=" * 60)

    if args.cam_index is None:
        try:
            measure_rtsp(args.rtsp_url)
        except RuntimeError as exc:
            print(f"\n❌ {exc}")
            sys.exit(1)
        return

    results = []
    # 1) Cấu hình CHUẨN trước
    for name, bid in BACKENDS:
        r = try_config(args.cam_index, name, bid, *TARGET, "MJPG")
        if r:
            results.append((f"{name}-{r[0]}x{r[1]}-MJPG", r[2], (r[0], r[1]) == TARGET))
            if r[2] >= 25 and (r[0], r[1]) == TARGET:
                print(f"\n✅ Đạt cấu hình chuẩn: {name} 1280x720 MJPG")
                break
    # 2) Chỉ khi chuẩn không đạt mới thử fallback (để biết webcam làm được gì)
    if not any(ok and fps >= 25 for _, fps, ok in results):
        print("\n[!] Cấu hình chuẩn KHÔNG đạt. Thử các cấu hình khác để tham khảo...")
        name, bid = BACKENDS[0]
        for w, h in FALLBACKS:
            r = try_config(args.cam_index, name, bid, w, h, "MJPG")
            if r:
                results.append((f"{name}-{r[0]}x{r[1]}-MJPG", r[2], False))

    print("\n" + "=" * 60 + "\nTỔNG KẾT\n" + "=" * 60)
    for n, fps, _ in sorted(results, key=lambda x: -x[1]):
        print(f"  {fps:5.1f} fps  {n}")
    if not any(ok and fps >= 25 for _, fps, ok in results):
        print("\n❌ Không đạt 1280x720 @ ≥25 fps.")
        print("  → Cắm thẳng cổng USB 3.0 (không qua hub), tắt auto-exposure/low-light boost, update driver.")
        print("  → Nếu phải đổi chuẩn (vd 640x480): đổi cho TOÀN BỘ dataset + sửa --width/--height + báo cáo.")
        sys.exit(1)
    print("\n✅ Dùng mặc định của collector.py (không cần đổi tham số).")


if __name__ == "__main__":
    main()
