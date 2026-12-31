"""
generate_action_plan.py — Sinh session_action_plan.csv (thứ tự action RANDOM).

Mỗi (subject, session): 10 action x 2 rep = 20 instance, thứ tự ngẫu nhiên,
không có 2 action giống nhau đứng liền kề. Deterministic theo --seed.

    python tools/generate_action_plan.py --subjects 20 --seed 2026 \
        --out data/plans/session_action_plan.csv
"""
import argparse
import csv
import random
import sys
from pathlib import Path

from actions import REPS_PER_ACTION, session_actions


def make_sequence(rng: random.Random, action_ids, reps=REPS_PER_ACTION):
    """Trả list action_id độ dài len(action_ids)*reps, không lặp liền kề."""
    for _ in range(5000):
        left = {a: reps for a in action_ids}
        seq, last, ok = [], None, True
        for _ in range(len(action_ids) * reps):
            cand = [a for a in action_ids if left[a] > 0 and a != last]
            if not cand:
                ok = False
                break
            a = rng.choices(cand, weights=[left[c] for c in cand])[0]
            left[a] -= 1
            seq.append(a)
            last = a
        if ok:
            return seq
    raise RuntimeError("Không sinh được plan hợp lệ")


def plan_rows(subject_no: int, session_no: int, seed: int):
    rng = random.Random(f"{seed}-{subject_no}-{session_no}")
    acts = session_actions(session_no)
    names = {a[0]: a[1] for a in acts}
    seq = make_sequence(rng, [a[0] for a in acts])
    count = {}
    rows = []
    for i, aid in enumerate(seq, 1):
        count[aid] = count.get(aid, 0) + 1
        rows.append({
            "subject_id": f"subject_{subject_no:03d}",
            "session_id": f"session_{session_no:02d}",
            "sequence_index": i,
            "action_id": aid,
            "action_name": names[aid],
            "rep": count[aid],
        })
    return rows


FIELDS = ["subject_id", "session_id", "sequence_index",
          "action_id", "action_name", "rep"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/plans/session_action_plan.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for s in range(1, args.subjects + 1):
            for ss in range(1, 5):
                for r in plan_rows(s, ss, args.seed):
                    w.writerow(r)
                    n += 1
    per_session = len(session_actions(1)) * REPS_PER_ACTION
    print(f"[Plan] {n} dòng ({args.subjects} subjects x 4 sessions x "
          f"{per_session}) → {out}")


if __name__ == "__main__":
    main()
