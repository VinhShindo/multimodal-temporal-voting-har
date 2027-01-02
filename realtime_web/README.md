# CTMF Realtime Web

Giao diện độc lập cho người dùng và admin. Backend dùng FastAPI; Supabase được bật khi cấu hình `SUPABASE_URL` và `SUPABASE_KEY`. Chưa kết nối database thì app chạy demo với dữ liệu mẫu trong bộ nhớ.

## Chạy local

```bash
cd realtime_web
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Mở `http://localhost:8000`. Chuyển giữa khu vực **Người dùng** và **Admin** bằng menu trái. Demo mode không lưu dữ liệu qua lần khởi động lại.

## Supabase

Điền URL và anon/service key phù hợp vào `.env` sau khi có thông tin project. Tạo bảng `sessions` với các cột `id` (text, primary key), `owner_id` (text), `name` (text), `status` (text), `started_at` (timestamptz), `ended_at` (timestamptz), `duration_sec` (numeric), `segments` (jsonb), `created_at` (timestamptz). Bật Row Level Security và policy phù hợp trước khi đưa lên môi trường dùng thật. Không đưa service-role key vào frontend.

Kiểm tra credential và quyền truy vấn bảng:

```bash
python check_supabase.py
```

Script đọc `realtime_web/.env`, thử `SELECT ... LIMIT 1` trên bảng đã cấu hình và không in key ra terminal.

## Các trang giao diện riêng

Mỗi route có file HTML riêng trong `pages/` và có thể mở trực tiếp sau khi chạy FastAPI:

- User: `/pages/user/dashboard.html`, `start-session.html`, `realtime.html`, `history.html`, `report.html`, `guide.html`, `privacy.html`.
- Admin: `/pages/admin/overview.html`, `users.html`, `devices.html`, `sessions.html`, `models.html`, `audit-log.html`.

Các trang dùng chung layout/style và đăng nhập; quyền role được kiểm tra khi điều hướng trong UI. App source gồm `app.py`, `static/` và `pages/`.

## Phạm vi hiện tại

Các trang dashboard, hướng dẫn thiết bị, tạo phiên, realtime demo, lịch sử, báo cáo, quyền riêng tư, admin overview, thiết bị, sessions và cấu hình đã có. Endpoint websocket `/ws/live/{session_id}` hiện phát prediction demo để hoàn thiện UI. Cần nối `ContinuousPredictor` và streaming preprocessing vào backend sau khi chốt checkpoint/deployment; chưa giả lập rằng suy luận mô hình thật đang chạy.
