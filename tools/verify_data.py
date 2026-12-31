"""
verify_data.py — QC 1 session sau khi thu (checklist mục 46/63 của phương án).

    python tools/verify_data.py data/raw/subject_001/session_01
Exit code 0 = PASS, 1 = có lỗi.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from actions import REPS_PER_ACTION, SESSION_GROUP, session_actions

problems, warnings = [], []


def fail(msg):
    problems.append(msg); print(f"   ❌ {msg}")


def warn(msg):
    warnings.append(msg); print(f"   ⚠️  {msg}")


def ok(msg):
    print(f"   ✅ {msg}")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stream_stats(ts, label, min_rate, max_gap_ms=100):
    dur = (ts[-1] - ts[0]) / 1000.0
    rate = len(ts) / dur if dur > 0 else 0
    gaps = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] - ts[i - 1] > max_gap_ms]
    print(f"   {label}: {len(ts)} mẫu, {dur:.1f}s, {rate:.1f}/s, "
          f"gap>{max_gap_ms}ms={len(gaps)} (max {max(gaps, default=0)}ms)")
    if rate < min_rate:
        fail(f"{label} rate {rate:.1f} < {min_rate}")
    return dur, rate, gaps


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir", type=Path)
    a = ap.parse_args()
    sdir = a.session_dir
    session_short = sdir.name                       # session_01
    subject_id = sdir.parent.name                   # subject_001
    session_full = f"{subject_id}_{session_short}"
    session_no = int(session_short.split("_")[1])
    print(f"\n=== VERIFY {session_full} ===")

    meta_p = sdir / "metadata" / f"{session_full}_metadata.json"
    video_p = sdir / "video" / f"{session_full}.mp4"
    frames_p = sdir / "video" / f"{session_full}_frames.csv"
    imu_p = sdir / "imu" / f"{session_full}_imu.csv"
    log_p = sdir / f"{session_full}_action_log.csv"
    ann_final = sdir / "annotation" / f"{session_full}_annotation.csv"
    ann_draft = sdir / "annotation" / f"{session_full}_annotation_draft.csv"
    eaf_final = sdir / "annotation" / f"{session_full}.eaf"

    # ---- Metadata ----
    print("\n[Metadata]")
    meta = None
    if meta_p.exists():
        meta = json.load(open(meta_p, encoding="utf-8"))
        ok(f"metadata ({meta.get('status')})")
        if meta.get("status") != "completed":
            warn(f"session status = {meta.get('status')}")
        cam = meta["camera"]
        if cam["resolution"] != "1280x720":
            warn(f"resolution {cam['resolution']} ≠ 1280x720 chuẩn")
        for k in ("camera_height_m", "distance_m", "angle_deg"):
            if cam.get(k) is None:
                warn(f"thiếu camera.{k}")
        for k in ("location", "lighting", "floor"):
            if not meta["environment"].get(k):
                warn(f"thiếu environment.{k}")
        if not meta.get("operator"):
            warn("thiếu operator")
    else:
        fail(f"thiếu {meta_p.name}")

    # ---- Video ----
    print("\n[Video]")
    v_start = v_end = None
    if video_p.exists():
        import cv2
        cap = cv2.VideoCapture(str(video_p))
        if not cap.isOpened():
            fail("không mở được video")
        else:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ok(f"{w}x{h} @ {fps:.1f} fps, {n} frames, {n / fps:.1f}s")
            cap.release()
            if frames_p.exists():
                fr = read_csv(frames_p)
                if abs(len(fr) - n) > 2:
                    fail(f"frames.csv ({len(fr)}) ≠ số frame video ({n})")
                ts = [int(r["timestamp_utc_ms"]) for r in fr]
                v_start, v_end = ts[0], ts[-1]
                dups = sum(int(r["dup"]) for r in fr)
                print(f"   frames.csv: {len(fr)} dòng, dup={dups} ({100 * dups / max(1, len(fr)):.1f}%)")
                if dups / max(1, len(fr)) > 0.15:
                    warn("quá nhiều frame lặp (>15%) — camera đang tụt FPS")
                if fps < 25:
                    warn(f"FPS {fps:.1f} < 25")
                dur_min = (v_end - v_start) / 60000
                print(f"   thời lượng {dur_min:.1f} phút")
                if not 6 <= dur_min <= 20:
                    warn("thời lượng ngoài khoảng 6–20 phút dự kiến")
            else:
                fail(f"thiếu {frames_p.name}")
    else:
        fail(f"thiếu {video_p.name}")

    # ---- IMU ----
    print("\n[IMU]")
    if imu_p.exists():
        rows = read_csv(imu_p)
        if len(rows) < 100:
            fail("quá ít mẫu IMU")
        else:
            ts = [int(r["timestamp_utc_ms"]) for r in rows]
            if any(ts[i] < ts[i - 1] for i in range(1, len(ts))):
                fail("timestamp IMU không đơn điệu")
            stream_stats(ts, "IMU", 45)
            seq = [int(r["seq"]) for r in rows]
            missing = seq[-1] - seq[0] + 1 - len(seq)
            print(f"   seq: mất {missing} mẫu ({100 * missing / max(1, len(rows)):.2f}%)")
            if missing / len(rows) > 0.02:
                fail("mất >2% mẫu IMU")
            bad = sum(int(r["imu_ok"]) == 0 for r in rows)
            if bad:
                warn(f"{bad} mẫu imu_ok=0 (đọc I2C lỗi → giá trị cũ)")
            if v_start is not None:
                if ts[0] <= v_start and ts[-1] >= v_end:
                    ok("IMU phủ trọn video")
                else:
                    fail(f"IMU không phủ hết video (IMU {ts[0]}..{ts[-1]}, video {v_start}..{v_end})")
        if meta and meta.get("sync", {}).get("drift_ms") is not None:
            d = meta["sync"]["drift_ms"]
            (warn if abs(d) > 50 else ok)(f"clock drift trong session = {d:+.1f} ms")
        if meta and not meta.get("sync", {}).get("sync_timestamp"):
            fail("thiếu sync event")
    else:
        fail(f"thiếu {imu_p.name}")

    # ---- Action log + annotation ----
    print("\n[Action / Annotation]")
    if log_p.exists():
        ok(f"action log: {len(read_csv(log_p))} take")
    else:
        fail(f"thiếu {log_p.name}")

    if ann_final.exists():
        ann_p, src = ann_final, "FINAL (ELAN)"
        ok(f"có annotation chính thức: {ann_final.name}")
    elif ann_draft.exists():
        ann_p, src = ann_draft, "NHÁP (chưa ELAN)"
        warn("chưa có annotation chính thức từ ELAN — đang kiểm tra bản nháp")
    else:
        ann_p = None
        fail("không có annotation")
    if not eaf_final.exists():
        warn(f"chưa có {eaf_final.name} (ELAN chính thức)")

    if ann_p:
        ann = read_csv(ann_p)
        valid = [r for r in ann if r["status"] == "valid"]
        exp_ids = {a[0] for a in session_actions(session_no)}
        cnt = {}
        for r in valid:
            cnt[int(r["class_id"])] = cnt.get(int(r["class_id"]), 0) + 1
        print(f"   nguồn: {src}; valid={len(valid)} invalid={sum(r['status']=='invalid' for r in ann)} "
              f"deviation={sum(r['status']=='deviation' for r in ann)}")
        if set(cnt) - exp_ids:
            fail(f"có class ngoài nhóm {SESSION_GROUP[session_no]}: {sorted(set(cnt) - exp_ids)}")
        for aid in sorted(exp_ids):
            if cnt.get(aid, 0) != REPS_PER_ACTION:
                fail(f"action {aid}: {cnt.get(aid, 0)}/{REPS_PER_ACTION} valid")
        expected_valid = len(exp_ids) * REPS_PER_ACTION
        if len(valid) == expected_valid and all(
                cnt.get(a, 0) == REPS_PER_ACTION for a in exp_ids):
            ok(f"đủ {expected_valid} valid (10 action x {REPS_PER_ACTION} rep)")
        for r in ann:
            if int(r["start_ms"]) >= int(r["end_ms"]):
                fail(f"start>=end ở instance {r['instance_id']}")
        vs = sorted(valid, key=lambda r: int(r["start_ms"]))
        for i in range(1, len(vs)):
            if int(vs[i]["start_ms"]) < int(vs[i - 1]["end_ms"]):
                fail(f"overlap giữa instance {vs[i-1]['instance_id']} và {vs[i]['instance_id']}")
        if v_start is not None and vs:
            if int(vs[-1]["end_ms"]) > (v_end - v_start) + 500:
                fail("annotation vượt quá độ dài video")

    print("\n================ KẾT QUẢ ================")
    print(f"Lỗi: {len(problems)} | Cảnh báo: {len(warnings)}")
    print("PASS ✅" if not problems else "FAIL ❌ — xử lý/thu lại trước khi sang subject sau")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
