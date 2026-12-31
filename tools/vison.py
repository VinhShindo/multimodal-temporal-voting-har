import cv2
import queue
import threading
import time


SHARPEN_AMOUNT = 0.0
SHARPEN_SIGMA = 1.5

class VideoCapture:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.q = queue.Queue()
        thread = threading.Thread(target=self._reader, daemon=True)
        thread.start()

    def _reader(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            if not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def release(self):
        self.cap.release()


# Thay bằng thông tin RTSP của bạn; không chia sẻ URL chứa mật khẩu.
url = "rtsp://admin:Fitdnu12@192.168.167.163:554/stream1"
camera = VideoCapture(url)
fps = 0.0
fps_frames = 0
fps_started = time.perf_counter()

try:
    while True:
        frame = camera.read()
        if frame is None:
            continue

        fps_frames += 1
        now = time.perf_counter()
        elapsed = now - fps_started
        if elapsed >= 1.0:
            fps = fps_frames / elapsed
            fps_frames = 0
            fps_started = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

        if SHARPEN_AMOUNT > 0:
            blurred = cv2.GaussianBlur(frame, (0, 0), SHARPEN_SIGMA)
            display_frame = cv2.addWeighted(
                frame, 1 + SHARPEN_AMOUNT, blurred, -SHARPEN_AMOUNT, 0
            )
        else:
            display_frame = frame.copy()

        height, width = frame.shape[:2]
        cv2.putText(
            display_frame, f"FPS: {fps:.1f}", (10, height - 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        cv2.putText(
            display_frame,
            f"Do net nguon: {sharpness:.0f} | Lam net: {SHARPEN_AMOUNT:.1f}",
            (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        cv2.putText(
            display_frame,
            f"Nguon: {width}x{height} | '[' giam, ']' tang, '0' tat",
            (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        cv2.imshow("RTSP Camera", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("]"):
            SHARPEN_AMOUNT = min(0.5, SHARPEN_AMOUNT + 0.1)
        elif key == ord("["):
            SHARPEN_AMOUNT = max(0.0, SHARPEN_AMOUNT - 0.1)
        elif key == ord("0"):
            SHARPEN_AMOUNT = 0.0
finally:
    camera.release()
    if cv2.currentUIFramework():
        cv2.destroyAllWindows()