"""Export edited ELAN action boundaries to the project's annotation CSV."""

import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


REQUIRED_CSV_COLUMNS = {
    "instance_id",
    "class_id",
    "class_name",
    "group",
    "rep",
    "start_ms",
    "end_ms",
    "duration_ms",
    "status",
    "start_utc_ms",
    "end_utc_ms",
}
ACTION_LABEL = re.compile(r"^action_(\d+)(?:_rep_(.+))?$")
TIERS_TO_CHECK = ("activity", "action_id", "group")


def parse_tier(
    root: ET.Element,
    tier_id: str,
    time_slots: dict[str, int],
) -> list[tuple[str, int, int]]:
    tier = next(
        (item for item in root.findall("./TIER") if item.get("TIER_ID") == tier_id),
        None,
    )
    if tier is None:
        raise ValueError(f"EAF thiếu tier bắt buộc: {tier_id}")

    records = []
    for annotation in tier.findall("./ANNOTATION"):
        alignable = annotation.find("./ALIGNABLE_ANNOTATION")
        if alignable is None:
            raise ValueError(
                f"Tier {tier_id} có annotation không căn chỉnh trực tiếp "
                "(REF_ANNOTATION); không thể đồng bộ an toàn"
            )
        value = alignable.findtext("./ANNOTATION_VALUE", default="")
        slot_start = alignable.get("TIME_SLOT_REF1")
        slot_end = alignable.get("TIME_SLOT_REF2")
        if slot_start not in time_slots or slot_end not in time_slots:
            raise ValueError(f"Tier {tier_id} tham chiếu time slot không hợp lệ")
        start_ms = time_slots[slot_start]
        end_ms = time_slots[slot_end]
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError(
                f"Tier {tier_id} có khoảng thời gian không hợp lệ: "
                f"{value!r} ({start_ms}-{end_ms} ms)"
            )
        records.append((value, start_ms, end_ms))
    return records


def row_key(row: dict[str, str]) -> tuple[int, str]:
    try:
        return int(row["instance_id"]), row["rep"].strip()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"instance_id không hợp lệ trong CSV: {row}") from exc


def read_source_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        missing = REQUIRED_CSV_COLUMNS.difference(fieldnames)
        if missing:
            raise ValueError(
                f"{path} thiếu cột CSV: {', '.join(sorted(missing))}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV annotation rỗng: {path}")
    return fieldnames, rows


def read_frame_zero_timestamp(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"frame_idx", "timestamp_utc_ms"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{path} phải có cột {', '.join(sorted(required))}"
            )
        for row in reader:
            try:
                frame_idx = int(row["frame_idx"])
                timestamp = int(row["timestamp_utc_ms"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Frame timestamp không hợp lệ trong {path}") from exc
            if frame_idx == 0:
                return timestamp
    raise ValueError(f"Không tìm thấy frame_idx=0 trong {path}")


def eaf_action_records(path: Path) -> tuple[list[tuple[str, int, int]], dict[str, list]]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"EAF không phải XML hợp lệ: {path}: {exc}") from exc

    time_slots = {}
    for slot in root.findall("./TIME_ORDER/TIME_SLOT"):
        slot_id = slot.get("TIME_SLOT_ID")
        value = slot.get("TIME_VALUE")
        if not slot_id or value is None:
            raise ValueError(f"EAF có TIME_SLOT thiếu id hoặc TIME_VALUE: {path}")
        try:
            time_slots[slot_id] = int(value)
        except ValueError as exc:
            raise ValueError(f"EAF có TIME_VALUE không hợp lệ: {value!r}") from exc

    action_records = parse_tier(root, "action_instance", time_slots)
    other_tiers = {
        tier_id: parse_tier(root, tier_id, time_slots)
        for tier_id in TIERS_TO_CHECK
    }
    return action_records, other_tiers


def sync_rows(
    source_rows: list[dict[str, str]],
    action_records: list[tuple[str, int, int]],
    other_tiers: dict[str, list],
    video_start_utc_ms: int,
) -> tuple[list[dict[str, str]], list[str], int]:
    expected: dict[tuple[int, str], dict[str, str]] = {}
    output_rows = [dict(row) for row in source_rows]
    row_indices: dict[tuple[int, str], int] = {}
    for index, row in enumerate(output_rows):
        if row["status"].strip() in {"valid", "deviation"}:
            key = row_key(row)
            if key in row_indices:
                raise ValueError(f"CSV có instance_id/rep hợp lệ bị trùng: {key}")
            row_indices[key] = index
            expected[key] = row

    eaf_actions: dict[tuple[int, str], tuple[int, int]] = {}
    for label, start_ms, end_ms in action_records:
        match = ACTION_LABEL.fullmatch(label.strip())
        if not match:
            raise ValueError(
                "Label trong action_instance phải có dạng "
                f"action_NNN_rep_R: {label!r}"
            )
        key = int(match.group(1)), (match.group(2) or "").strip()
        if key not in expected:
            raise ValueError(f"EAF chứa action không có trong CSV: {label!r}")
        if key in eaf_actions:
            raise ValueError(f"EAF có action_instance bị lặp: {label!r}")
        eaf_actions[key] = start_ms, end_ms

    missing_actions = expected.keys() - eaf_actions.keys()
    if missing_actions:
        missing = ", ".join(
            f"action_{instance:03d}_rep_{rep or '?'}"
            for instance, rep in sorted(missing_actions)
        )
        raise ValueError(f"EAF thiếu action_instance: {missing}")

    warnings = []
    for key, times in eaf_actions.items():
        row = expected[key]
        index = row_indices[key]
        start_ms, end_ms = times
        row_start, row_end = int(row["start_ms"]), int(row["end_ms"])
        if (row_start, row_end) != times:
            row["start_ms"] = str(start_ms)
            row["end_ms"] = str(end_ms)
        row["duration_ms"] = str(end_ms - start_ms)
        row["start_utc_ms"] = str(video_start_utc_ms + start_ms)
        row["end_utc_ms"] = str(video_start_utc_ms + end_ms)
        output_rows[index] = row

    ordered = sorted(eaf_actions.items(), key=lambda item: item[1][0])
    for (prev_key, (_, prev_end)), (next_key, (next_start, _)) in zip(
        ordered, ordered[1:]
    ):
        if next_start < prev_end:
            raise ValueError(
                f"Action bị chồng lấn trong EAF: {prev_key} và {next_key}"
            )

    for tier_id, records in other_tiers.items():
        if tier_id == "activity":
            expected_records = [
                (row["class_name"], *eaf_actions[key])
                for key, row in expected.items()
            ]
        elif tier_id == "action_id":
            expected_records = [
                (row["class_id"], *eaf_actions[key])
                for key, row in expected.items()
            ]
        else:
            expected_records = [
                (row["group"], *eaf_actions[key])
                for key, row in expected.items()
            ]
        expected_counter = Counter(expected_records)
        present_counter = Counter(records)
        missing = expected_counter - present_counter
        if missing:
            warnings.append(
                f"Tier {tier_id} không khớp action_instance ở "
                f"{sum(missing.values())} lượt; hãy căn lại tier này trong ELAN."
            )

    changed_count = sum(
        source_rows[index]["start_ms"] != output_rows[index]["start_ms"]
        or source_rows[index]["end_ms"] != output_rows[index]["end_ms"]
        for index in range(len(source_rows))
    )
    return output_rows, warnings, changed_count


def default_paths(session_dir: Path, eaf_path: Path | None):
    session_full = f"{session_dir.parent.name}_{session_dir.name}"
    annotation_dir = session_dir / "annotation"
    if eaf_path is None:
        final_eaf = annotation_dir / f"{session_full}.eaf"
        draft_eaf = annotation_dir / f"{session_full}_draft.eaf"
        eaf_path = final_eaf if final_eaf.is_file() else draft_eaf
    if not eaf_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file EAF: {eaf_path}")

    draft_csv = annotation_dir / f"{session_full}_annotation_draft.csv"
    final_csv = annotation_dir / f"{session_full}_annotation.csv"
    if eaf_path.stem.endswith("_draft"):
        source_csv = draft_csv if draft_csv.is_file() else final_csv
    else:
        source_csv = final_csv if final_csv.is_file() else draft_csv
    if not source_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy CSV annotation: {source_csv}")

    frames_csv = (
        session_dir / "video" / f"{session_full}_frames.csv"
    )
    if not frames_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy CSV frame video: {frames_csv}")

    if eaf_path.stem.endswith("_draft"):
        output_csv = annotation_dir / f"{session_full}_annotation_draft_synced.csv"
    else:
        output_csv = annotation_dir / f"{session_full}_annotation.csv"
    return eaf_path, source_csv, frames_csv, output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sync action_instance boundaries from ELAN EAF into the project's "
            "annotation CSV format."
        )
    )
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--eaf", type=Path, help="Defaults to final EAF, then draft EAF")
    parser.add_argument("--source-csv", type=Path, help="Defaults to the session annotation CSV")
    parser.add_argument("--frames-csv", type=Path, help="Defaults to the session video frame CSV")
    parser.add_argument("--output", type=Path, help="Defaults to a new synced draft or final CSV")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output file if it already exists",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    session_dir = args.session_dir
    eaf_path, source_csv, frames_csv, output_csv = default_paths(
        session_dir, args.eaf
    )
    if args.source_csv:
        source_csv = args.source_csv
    if args.frames_csv:
        frames_csv = args.frames_csv
    if args.output:
        output_csv = args.output

    if output_csv.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output đã tồn tại: {output_csv}. Dùng --overwrite nếu muốn thay."
        )

    fieldnames, source_rows = read_source_csv(source_csv)
    video_start_utc_ms = read_frame_zero_timestamp(frames_csv)
    action_records, other_tiers = eaf_action_records(eaf_path)
    output_rows, warnings, changed_count = sync_rows(
        source_rows, action_records, other_tiers, video_start_utc_ms
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_csv.with_name(output_csv.name + ".tmp")
    try:
        with temp_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
        temp_path.replace(output_csv)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    print(f"EAF: {eaf_path}")
    print(f"CSV nguồn: {source_csv}")
    print(f"CSV đã đồng bộ: {output_csv}")
    print(f"Số lượt: {len(action_records)}; ranh giới đã đổi: {changed_count}")
    for warning in warnings:
        print(f"[CẢNH BÁO] {warning}", file=sys.stderr)
    if eaf_path.stem.endswith("_draft"):
        print(
            "[LƯU Ý] Đây là EAF nháp; CSV đầu ra vẫn là bản nháp, "
            "chưa được xác nhận ground truth."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
