from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(Path(__file__).with_name(".env"))
ROOT = Path(__file__).parent
app = FastAPI(title="CTMF Realtime", version="0.1.0")
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")
app.mount("/pages", StaticFiles(directory=ROOT / "pages", html=True), name="pages")


@app.get("/api/demo/clips")
def demo_clips_manifest():
    manifest = ROOT / "static" / "demo" / "cwv-sub18-demo.json"
    if not manifest.is_file():
        raise HTTPException(status_code=404, detail="Demo manifest is unavailable")
    return JSONResponse(json.loads(manifest.read_text(encoding="utf-8")))

DEMO = [
    {"id":"S-2408","owner_id":"user-demo","name":"Buổi vận động sáng","status":"completed","started_at":"2026-12-31T08:10:00Z","ended_at":"2026-12-31T08:22:00Z","duration_sec":720,"segments":[{"action":"Đi bộ","start_sec":24,"end_sec":202,"confidence":.91},{"action":"Đứng","start_sec":202,"end_sec":315,"confidence":.87},{"action":"Đi bộ","start_sec":315,"end_sec":522,"confidence":.89},{"action":"Nghỉ","start_sec":522,"end_sec":720,"confidence":.94}]},
    {"id":"S-2407","owner_id":"user-demo","name":"Kiểm tra tư thế","status":"completed","started_at":"2026-12-30T16:30:00Z","ended_at":"2026-12-30T16:38:00Z","duration_sec":480,"segments":[{"action":"Đứng","start_sec":10,"end_sec":155,"confidence":.88},{"action":"Ngồi","start_sec":155,"end_sec":410,"confidence":.93}]},
]
sessions = {row["id"]: row for row in DEMO}


def supabase_client(access_token: str | None = None):
    url = os.getenv("SUPABASE_URL")
    key = (os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
           or os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_SECRET_KEY"))
    if not url or not key:
        return None
    from supabase import create_client
    client = create_client(url, key)
    if access_token:
        client.postgrest.auth(access_token)
    return client


def fetch_sessions(owner_id: str | None = None, access_token: str | None = None):
    client = supabase_client(access_token)
    if client:
        query = client.table(os.getenv("SUPABASE_TABLE", "sessions")).select("*")
        if owner_id:
            query = query.eq("owner_id", owner_id)
        return query.order("started_at", desc=True).execute().data
    rows = list(sessions.values())
    if owner_id:
        rows = [r for r in rows if r["owner_id"] == owner_id]
    return sorted(rows, key=lambda r: r["started_at"], reverse=True)


def now_iso():
    return datetime.now(timezone.utc).isoformat()


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    configured = bool(os.getenv("SUPABASE_URL") and (os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_SECRET_KEY")))
    return {"status":"ok", "database":"supabase" if configured else "demo-memory", "inference":"demo", "model_ready":False}


@app.post("/api/auth/login")
def login(payload: dict):
    email = str(payload.get("email", "")).strip().lower()
    client = supabase_client()
    if client:
        result = client.auth.sign_in_with_password({"email": email, "password": payload.get("password", "")})
        auth_user = result.user
        metadata = getattr(auth_user, "user_metadata", {}) or {}
        return {"user": {"id": auth_user.id, "name": metadata.get("name") or email.split("@")[0], "email": email, "role": metadata.get("role", "user")}, "access_token": result.session.access_token}
    role = "admin" if email.startswith("admin") else "user"
    name = "Admin Vinh" if role == "admin" else "Vinh Le"
    return {"user": {"id": "admin-demo" if role == "admin" else "user-demo", "name": name, "email": email, "role": role}, "demo": True}


@app.post("/api/auth/register")
def register(payload: dict):
    client = supabase_client()
    if not client:
        return {"message": "Supabase Auth chưa cấu hình; hiện chỉ có thể dùng chế độ demo."}
    result = client.auth.sign_up({"email": payload.get("email", ""), "password": payload.get("password", ""), "options": {"data": {"name": payload.get("name", ""), "role": "user"}}})
    auth_user = result.user
    if not auth_user:
        return {"message": "Supabase chưa trả tài khoản; kiểm tra email hoặc cấu hình xác nhận email."}
    session = getattr(result, "session", None)
    return {"user": ({"id": auth_user.id, "name": payload.get("name") or payload.get("email", "").split("@")[0], "email": auth_user.email, "role": "user"} if session else None), "access_token": session.access_token if session else None, "message": "Tạo tài khoản thành công." if session else "Kiểm tra email để xác nhận tài khoản."}


@app.post("/api/auth/change-password")
def change_password(payload: dict, authorization: str | None = Header(default=None)):
    token = bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Đăng nhập trước khi đổi mật khẩu.")
    client = supabase_client(token)
    if not client:
        raise HTTPException(status_code=503, detail="Supabase Auth chưa cấu hình.")
    try:
        auth_user = client.auth.get_user(token).user
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Phiên đăng nhập không hợp lệ.") from exc
    password = str(payload.get("password", ""))
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Mật khẩu mới tối thiểu 8 ký tự.")
    secret_key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_KEY")
    if not secret_key:
        raise HTTPException(status_code=503, detail="Không thể xác thực quyền đổi mật khẩu.")
    try:
        url = os.getenv("SUPABASE_URL")
        from supabase import create_client
        admin_client = create_client(url, secret_key)
        admin_client.auth.admin.update_user_by_id(auth_user.id, {"password": password})
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Không đổi được mật khẩu.") from exc
    return {"message": "Đổi mật khẩu thành công."}


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


@app.get("/api/sessions")
def list_sessions(owner_id: str | None = None, authorization: str | None = Header(default=None)):
    return fetch_sessions(owner_id, bearer_token(authorization))


@app.post("/api/sessions")
def create_session(payload: dict, authorization: str | None = Header(default=None)):
    sid = "S-" + uuid.uuid4().hex[:6].upper()
    token = bearer_token(authorization)
    client = supabase_client(token)
    owner_id = str(payload.get("owner_id", "user-demo"))
    if client:
        if not token:
            raise HTTPException(status_code=401, detail="Đăng nhập trước khi tạo phiên.")
        try:
            auth_user = client.auth.get_user(token).user
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Access token không hợp lệ hoặc đã hết hạn.") from exc
        if not auth_user:
            raise HTTPException(status_code=401, detail="Không xác thực được tài khoản.")
        owner_id = str(auth_user.id)
    row = {"id":sid,"owner_id":owner_id,"name":payload.get("name","Phiên realtime mới"),"status":"live","started_at":now_iso(),"ended_at":None,"duration_sec":0,"segments":[]}
    if client:
        try:
            client.table(os.getenv("SUPABASE_TABLE", "sessions")).insert(row).execute()
        except Exception as exc:
            error = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {}
            if getattr(exc, "code", None) == "42501" or error.get("code") == "42501":
                raise HTTPException(status_code=403, detail="Supabase RLS từ chối INSERT vào sessions; kiểm tra policy INSERT theo owner_id = auth.uid().") from exc
            raise HTTPException(status_code=502, detail="Không lưu được phiên vào Supabase.") from exc
        try:
            activity_row = {
                "owner_id": owner_id,
                "name": row["name"],
                "status": "live",
                "started_at": row["started_at"],
                "consent_given": bool(payload.get("consent", True)),
                "source": "realtime_web",
                "metadata": {"legacy_session_id": sid},
            }
            activity_result = client.table("activity_sessions").insert(activity_row).execute()
            activity_id = (activity_result.data or [{}])[0].get("id")
            row["activity_session_id"] = activity_id
            client.table("audit_logs").insert({
                "actor_id": owner_id,
                "action": "SESSION_CREATED",
                "resource_type": "activity_session",
                "resource_id": activity_id or sid,
                "result": "success",
            }).execute()
        except Exception:
            pass
    else:
        sessions[sid] = row
    return row


@app.post("/api/sessions/{session_id}/stop")
def stop_session(session_id: str, authorization: str | None = Header(default=None)):
    client = supabase_client(bearer_token(authorization))
    if client:
        rows = client.table(os.getenv("SUPABASE_TABLE", "sessions")).select("*").eq("id", session_id).limit(1).execute().data
        row = rows[0] if rows else None
    else:
        row = sessions.get(session_id)
    if not row:
        return {"error":"session_not_found"}
    row["status"] = "completed"
    row["ended_at"] = now_iso()
    row["duration_sec"] = row.get("duration_sec") or 65
    row["segments"] = row.get("segments") or [
        {"action":"Đi bộ","start_sec":2,"end_sec":22,"confidence":.88},
        {"action":"Đứng","start_sec":22,"end_sec":44,"confidence":.84},
        {"action":"Đi bộ","start_sec":44,"end_sec":65,"confidence":.9},
    ]
    if client:
        client.table(os.getenv("SUPABASE_TABLE", "sessions")).update(row).eq("id", session_id).execute()
        try:
            activity_rows = client.table("activity_sessions").select("id").eq("owner_id", row.get("owner_id")).eq("name", row.get("name")).order("started_at", desc=True).limit(1).execute().data
            if activity_rows:
                activity_id = activity_rows[0]["id"]
                client.table("activity_sessions").update({
                    "status": "completed",
                    "ended_at": row["ended_at"],
                    "duration_sec": row["duration_sec"],
                }).eq("id", activity_id).execute()
                client.table("session_segments").delete().eq("session_id", activity_id).execute()
                segment_rows = [
                    {
                        "session_id": activity_id,
                        "action_name": segment["action"],
                        "start_sec": segment["start_sec"],
                        "end_sec": segment["end_sec"],
                        "confidence": segment["confidence"],
                        "model_name": "CWV-HAR demo",
                    }
                    for segment in row.get("segments", [])
                ]
                if segment_rows:
                    client.table("session_segments").insert(segment_rows).execute()
            client.table("audit_logs").insert({
                "actor_id": row.get("owner_id"),
                "action": "SESSION_COMPLETED",
                "resource_type": "activity_session",
                "resource_id": activity_rows[0]["id"] if activity_rows else session_id,
                "result": "success",
            }).execute()
        except Exception:
            pass
    return row


@app.get("/api/admin/summary")
def admin_summary():
    rows = fetch_sessions()
    return {"sessions":len(rows),"live":sum(r["status"] == "live" for r in rows),"completed":sum(r["status"] == "completed" for r in rows),"database":"supabase" if os.getenv("SUPABASE_URL") else "demo-memory","model":"Chưa kết nối checkpoint","inference":"UI demo"}


@app.get("/api/admin/dashboard")
def admin_dashboard(authorization: str | None = Header(default=None)):
    token = bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Đăng nhập quản trị viên trước.")
    user_client = supabase_client(token)
    if not user_client:
        raise HTTPException(status_code=503, detail="Supabase chưa được cấu hình.")
    try:
        auth_user = user_client.auth.get_user(token).user
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Phiên quản trị không hợp lệ.") from exc
    url = os.getenv("SUPABASE_URL")
    secret_key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_KEY")
    if not url or not secret_key:
        raise HTTPException(status_code=503, detail="Không truy cập được dữ liệu quản trị.")
    from supabase import create_client
    secret_client = create_client(url, secret_key)
    if not secret_client:
        raise HTTPException(status_code=503, detail="Không truy cập được dữ liệu quản trị.")
    try:
        profile_rows = secret_client.table("profiles").select("*").eq("id", auth_user.id).limit(1).execute().data
        if not profile_rows or profile_rows[0].get("role") != "admin":
            raise HTTPException(status_code=403, detail="Tài khoản không có quyền quản trị.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Không kiểm tra được quyền quản trị.") from exc

    def read_table(table: str):
        try:
            return secret_client.table(table).select("*").order("created_at", desc=True).execute().data or []
        except Exception:
            return []

    profiles = read_table("profiles")
    settings = read_table("user_settings")
    devices = read_table("devices")
    connections = read_table("device_connections")
    audit_logs = read_table("audit_logs")
    activity_sessions = read_table("activity_sessions")
    segments = read_table("session_segments")
    try:
        legacy_sessions = secret_client.table(os.getenv("SUPABASE_TABLE", "sessions")).select("*").execute().data or []
    except Exception:
        legacy_sessions = []

    session_ids = {str(row.get("id")) for row in activity_sessions}
    for row in legacy_sessions:
        if str(row.get("id")) not in session_ids:
            activity_sessions.append({
                "id": row.get("id"),
                "owner_id": row.get("owner_id"),
                "name": row.get("name"),
                "status": row.get("status"),
                "started_at": row.get("started_at"),
                "ended_at": row.get("ended_at"),
                "duration_sec": row.get("duration_sec"),
            })

    segments_by_session = {}
    for segment in segments:
        segments_by_session.setdefault(str(segment.get("session_id")), []).append({
            "action": segment.get("action_name"),
            "start_sec": float(segment.get("start_sec") or 0),
            "end_sec": float(segment.get("end_sec") or 0),
            "confidence": float(segment.get("confidence") or 0),
        })
    for row in legacy_sessions:
        sid = str(row.get("id"))
        if sid not in segments_by_session:
            segments_by_session[sid] = row.get("segments") or []

    profile_by_id = {str(profile.get("id")): profile for profile in profiles}
    sessions_out = []
    for row in sorted(activity_sessions, key=lambda r: r.get("started_at") or "", reverse=True):
        sid = str(row.get("id"))
        owner = profile_by_id.get(str(row.get("owner_id")))
        sessions_out.append({
            "id": sid,
            "owner_id": str(row.get("owner_id") or ""),
            "owner_name": owner.get("name") if owner else "",
            "name": row.get("name") or f"Phiên {sid[:8]}",
            "status": row.get("status") or "completed",
            "started_at": row.get("started_at"),
            "ended_at": row.get("ended_at"),
            "duration_sec": row.get("duration_sec") or 0,
            "segments": segments_by_session.get(sid, []),
        })

    live = sum(row["status"] == "live" for row in sessions_out)
    completed = sum(row["status"] == "completed" for row in sessions_out)
    conf_values = [
        segment.get("confidence", 0)
        for row in sessions_out
        for segment in row["segments"]
        if segment.get("confidence") is not None
    ]
    return {
        "profiles": profiles,
        "settings": settings,
        "devices": devices,
        "connections": connections,
        "audit_logs": audit_logs,
        "sessions": sessions_out,
        "summary": {
            "sessions": len(sessions_out),
            "live": live,
            "completed": completed,
            "users": len(profiles),
            "admins": sum(profile.get("role") == "admin" for profile in profiles),
            "devices": len(devices),
            "online_devices": sum(device.get("status") == "online" for device in devices),
            "average_confidence": round(sum(conf_values) / len(conf_values), 4) if conf_values else 0,
            "database": "supabase",
        },
    }


@app.websocket("/ws/live/{session_id}")
async def live_socket(ws: WebSocket, session_id: str):
    await ws.accept()
    actions = [("Đi bộ",.91),("Đứng",.86),("Đi bộ",.89),("Ngồi",.93)]
    i = 0
    try:
        while True:
            action, confidence = actions[i % len(actions)]
            await ws.send_json({"type":"prediction","session_id":session_id,"action":action,"confidence":confidence,"elapsed_sec":i*2,"modalities":{"rgb":"connected","skeleton":"connected","imu":"connected"},"inference":"demo"})
            i += 1
            await asyncio.sleep(2)
    except (WebSocketDisconnect, RuntimeError):
        return
