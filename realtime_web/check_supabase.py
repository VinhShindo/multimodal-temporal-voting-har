"""Check Supabase credentials and a table query without printing secrets."""
from __future__ import annotations

import os
import sys
from pathlib import Path

def load_local_env() -> None:
    """Load simple KEY=VALUE entries without requiring python-dotenv."""
    env_path = Path(__file__).with_name(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(name, value)


load_local_env()


def main() -> int:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = next((os.getenv(name, "").strip() for name in (
        "SUPABASE_SECRET_KEY", "SUPABASE_KEY", "SUPABASE_ANON_KEY",
        "SUPABASE_PUBLISHABLE_KEY",
    ) if os.getenv(name, "").strip()), "")
    table = os.getenv("SUPABASE_TABLE", "sessions").strip()

    missing = [name for name, value in (("SUPABASE_URL", url), ("SUPABASE_KEY / SUPABASE_ANON_KEY / SUPABASE_PUBLISHABLE_KEY / SUPABASE_SECRET_KEY", key)) if not value]
    if missing:
        print("Chưa cấu hình: " + ", ".join(missing))
        print("Điền các giá trị vào realtime_web/.env rồi chạy lại.")
        return 2

    try:
        from supabase import create_client
    except ImportError:
        print("Thiếu package supabase. Chạy: python -m pip install supabase")
        return 2

    try:
        client = create_client(url, key)
        result = client.table(table).select("*").limit(1).execute()
        count = len(result.data or [])
        print("Kết nối Supabase: OK")
        print(f"Truy vấn bảng '{table}': OK ({count} dòng mẫu trả về)")
        print("Không in URL/key để tránh lộ thông tin cấu hình.")
        return 0
    except Exception as exc:  # report useful class/message while redacting configured secrets
        message = str(exc).replace(key, "[REDACTED]").replace(url, "[SUPABASE_URL]")
        print("Kết nối/truy vấn Supabase: FAILED")
        print(f"{type(exc).__name__}: {message[:1200]}")
        print("Kiểm tra URL, key, tên bảng và quyền SELECT/RLS của key đang dùng.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
