"""
elan_draft.py — Sinh file ELAN .eaf NHÁP từ mốc bấm phím của operator.

Mục đích: annotator mở file nháp rồi chỉ việc kéo lại biên start/end cho chính xác
thay vì vẽ 50 segment từ đầu. File nháp đặt tên *_draft.eaf — KHÔNG phải ground truth.
Sau khi chỉnh, Save As  subject_XXX_session_YY.eaf  (file chính thức).

Tiers: activity | action_instance | action_id | group | notes
"""
from datetime import datetime
from xml.sax.saxutils import escape, quoteattr


def _segments_with_background(segs, video_end_ms):
    """segs: list dict (đã sort) -> thêm background vào khoảng trống."""
    out, cur = [], 0
    for s in segs:
        if s["start_ms"] > cur:
            out.append({"label": "background", "start_ms": cur,
                        "end_ms": s["start_ms"]})
        out.append({"label": s["class_name"], "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"]})
        cur = max(cur, s["end_ms"])
    if video_end_ms > cur:
        out.append({"label": "background", "start_ms": cur,
                    "end_ms": video_end_ms})
    return out


def write_draft_eaf(path, media_rel_path, rows, video_end_ms,
                    author="collector"):
    """rows: các take (mọi status) với key: instance_id, class_id, class_name,
    group, rep, take_id, start_ms, end_ms, status, notes."""
    kept = sorted([r for r in rows if r["status"] in ("valid", "deviation")],
                  key=lambda r: r["start_ms"])
    activity_rows = []
    for row in rows:
        if row["status"] in ("valid", "deviation"):
            activity_rows.append(row)
        elif row["status"] == "invalid":
            activity_rows.append({
                **row,
                "class_name": f"invalid_{row['class_name']}",
            })
    activity_rows.sort(key=lambda r: r["start_ms"])
    tiers = {"activity": [], "action_instance": [], "action_id": [],
             "group": [], "notes": []}
    for seg in _segments_with_background(activity_rows, video_end_ms):
        tiers["activity"].append((seg["start_ms"], seg["end_ms"], seg["label"]))
    for r in kept:
        a, b = r["start_ms"], r["end_ms"]
        tiers["action_instance"].append((a, b, f"action_{r['instance_id']}"
                                         + (f"_rep_{r['rep']}" if r["rep"] != "" else "")))
        tiers["action_id"].append((a, b, str(r["class_id"])))
        tiers["group"].append((a, b, r["group"]))
    for r in sorted(rows, key=lambda r: r["start_ms"]):
        txt = []
        if r["status"] != "valid":
            txt.append(r["status"])
        if r["notes"]:
            txt.append(r["notes"])
        if txt:
            tiers["notes"].append((r["start_ms"], r["end_ms"],
                                   f"take_{r['take_id']}: " + " | ".join(txt)))

    # Gom mọi annotation, rồi gán time-slot theo thứ tự thời gian tăng dần
    recs, aid = [], 0          # recs: [tier_id, aid, a, b, val]
    for tier_id, items in tiers.items():
        for a, b, val in items:
            if b <= a:
                b = a + 1
            aid += 1
            recs.append([tier_id, aid, int(a), int(b), val])
    points = []                # (time, rec_index, 0/1)
    for i, r in enumerate(recs):
        points.append((r[2], i, 0))
        points.append((r[3], i, 1))
    points.sort()
    slot_of = {}
    for n, (t, i, side) in enumerate(points, 1):
        slot_of[(i, side)] = (n, t)
    time_order = "".join(
        f'<TIME_SLOT TIME_SLOT_ID="ts{n}" TIME_VALUE="{max(0, t)}"/>'
        for (n, t) in sorted(slot_of.values()))
    xml_tiers = []
    for tier_id in tiers:
        anns = []
        for i, r in enumerate(recs):
            if r[0] != tier_id:
                continue
            anns.append(
                f'<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a{r[1]}" '
                f'TIME_SLOT_REF1="ts{slot_of[(i, 0)][0]}" '
                f'TIME_SLOT_REF2="ts{slot_of[(i, 1)][0]}">'
                f'<ANNOTATION_VALUE>{escape(r[4])}</ANNOTATION_VALUE>'
                f'</ALIGNABLE_ANNOTATION></ANNOTATION>')
        xml_tiers.append(
            f'<TIER LINGUISTIC_TYPE_REF="default-lt" TIER_ID="{tier_id}">'
            + "".join(anns) + "</TIER>")

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<ANNOTATION_DOCUMENT AUTHOR={quoteattr(author)} '
        f'DATE="{datetime.now().astimezone().isoformat(timespec="seconds")}" '
        'FORMAT="3.0" VERSION="3.0" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:noNamespaceSchemaLocation="http://www.mpi.nl/tools/elan/EAFv3.0.xsd">'
        '<HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">'
        f'<MEDIA_DESCRIPTOR MEDIA_URL={quoteattr("./" + media_rel_path)} '
        f'MIME_TYPE="video/mp4" RELATIVE_MEDIA_URL={quoteattr("./" + media_rel_path)}/>'
        f'<PROPERTY NAME="lastUsedAnnotationId">{aid}</PROPERTY></HEADER>'
        f'<TIME_ORDER>{time_order}</TIME_ORDER>'
        + "".join(xml_tiers) +
        '<LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" '
        'LINGUISTIC_TYPE_ID="default-lt" TIME_ALIGNABLE="true"/>'
        '</ANNOTATION_DOCUMENT>\n')
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
