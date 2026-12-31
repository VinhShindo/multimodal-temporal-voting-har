"""Định nghĩa 20 hành động CHÍNH THỨC — dùng chung cho collector / plan / verify.
KHÔNG đổi ID sau khi bắt đầu thu chính thức."""

ACTIONS = [
    # Nhóm Movement — 0..9
    (0,  "standing",         "movement"),
    (1,  "sitting",          "movement"),
    (2,  "lying",            "movement"),
    (3,  "walking",          "movement"),
    (4,  "running",          "movement"),
    (5,  "standing_up",      "movement"),
    (6,  "sitting_down",     "movement"),
    (7,  "jumping",          "movement"),
    (8,  "turning",          "movement"),
    (9,  "bending",          "movement"),
    # Nhóm Gesture — 10..19
    (10, "waving_hand",      "gesture"),
    (11, "clapping",         "gesture"),
    (12, "pointing",         "gesture"),
    (13, "drinking",         "gesture"),
    (14, "using_phone",      "gesture"),
    (15, "picking_up",       "gesture"),
    (16, "carrying_object",  "gesture"),
    (17, "checking_time",    "gesture"),
    (18, "pocket_out",       "gesture"),
    (19, "pushing",          "gesture"),
]

# Vật dụng cần cho từng action (8 loại: ghế, thảm, cốc, điện thoại,
# chai nước, hộp nhỏ, đồng hồ đeo tay, áo có túi)
PROPS = {
    1: "Ghế", 2: "Thảm", 5: "Ghế", 6: "Ghế",
    13: "Cốc nước", 14: "Điện thoại", 15: "Chai nước",
    16: "Hộp nhỏ", 17: "Đồng hồ đeo tay", 18: "Áo có túi",
}

# Session 01/02 = movement ; Session 03/04 = gesture (mỗi session 10 action x 2 rep = 20)
SESSION_GROUP = {1: "movement", 2: "movement", 3: "gesture", 4: "gesture"}
REPS_PER_ACTION = 2

NO_ACTION_ID = 255          # dùng cho watch (hiển thị) khi background
BACKGROUND = "background"


def get_by_group(group: str):
    return [a for a in ACTIONS if a[2] == group]


def get_by_id(aid: int):
    for a in ACTIONS:
        if a[0] == aid:
            return a
    return None


def session_actions(session_no: int):
    return get_by_group(SESSION_GROUP[session_no])
