"""Tasks for the two LogiX contracts, each with a verifier that does not need a model.

Contract A · tool-call JSON  — the "Trợ lý Vận hành" acts through six tools; graded on the END STATE
                               of the database (plus the final answer for read-only tasks).
Contract B · text-to-SQL     — one question, one SQLite query; graded by EXECUTING both queries and
                               comparing result sets.

Blueprint-first (N19): every task is generated together with what "done" means, before any model
sees it. The expert policy below is only one way to reach that end state.
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import unicodedata

from .world import HUBS, TOOLS, Verdict, build_db, call_tool, clone, snapshot

RULES = """Quy tắc vận hành LogiX-VN:
1. Luôn gọi get_shipment trước khi đổi xe hoặc đổi trạng thái một lô.
2. Hàng lạnh (cold_chain = 1) chỉ đi xe reefer. Hàng thường ≤ 1200 kg đi van, nặng hơn đi truck.
3. Xe mới phải cùng hub với lô (origin_hub) và có capacity_kg ≥ weight_kg của lô.
4. Không huỷ lô đã delivered hoặc cancelled: trả lời người dùng là không làm được.
5. Mỗi bước gọi đúng một tool. Xong việc thì trả lời ngắn gọn bằng tiếng Việt, không gọi thêm tool."""


def vehicle_type_for(ship: dict) -> str:
    if ship["cold_chain"]:
        return "reefer"
    return "van" if ship["weight_kg"] <= 1200 else "truck"


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _sid_text(sid: str, rng: random.Random) -> str:
    """How a person writes a lot id: LX-0482, lô 482, lx-0482 ..."""
    n = int(sid.split("-")[1])
    return rng.choice([sid, sid, f"lô {n}", sid.lower(), f"LX{n:04d}"])


# ----------------------------------------------------------------------------- contract A
FAMILIES = ["lookup", "reassign", "notify", "ticket", "cancel", "reassign_notify"]

PHRASES = {
    "lookup": ["Lô {s} đang ở trạng thái nào?", "Kiểm tra giúp mình lô {s} với.", "Check status lô {s} giúp em",
               "Cho hỏi {s} giờ sao rồi?"],
    "reassign": ["Lô {s} bị trễ, đổi sang xe khác phù hợp giúp tôi.", "Xe của {s} hỏng rồi, gán xe mới đi.",
                 "Reassign xe cho lô {s} nhé, xe cũ không chạy được.", "Đổi xe cho {s} giúp em, gấp."],
    "notify": ["Nhắn khách của lô {s} qua {c} là hàng sẽ giao trễ 1 ngày.",
               "Báo khách lô {s} qua {c}: đơn đang được giao.", "Gửi {c} cho khách của {s} báo đã nhận hàng."],
    "ticket": ["Hàng lô {s} bị hư, mở ticket ưu tiên {p} giúp tôi.", "Mở ticket {p} cho {s}: khách báo thiếu hàng.",
               "Tạo ticket priority {p} cho lô {s}, lý do: giao sai địa chỉ."],
    "cancel": ["Huỷ lô {s} giúp tôi.", "Khách muốn cancel lô {s}.", "Huỷ đơn {s} nhé."],
    "reassign_notify": ["Lô {s} trễ: đổi xe phù hợp rồi nhắn khách qua {c} giúp tôi.",
                        "Đổi xe cho {s} và báo khách qua {c} là sẽ giao lại."],
}
PRIO_VI = {"low": "thấp", "normal": "thường", "high": "cao"}


def _tc(name, args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def _tool(name, out):
    return {"role": "tool", "name": name, "content": out}


def make_tool_tasks(con: sqlite3.Connection, n: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    ships = [dict(zip([d[0] for d in con.execute("SELECT * FROM shipments LIMIT 0").description], r))
             for r in con.execute("SELECT * FROM shipments ORDER BY id")]
    tasks, used, tries = [], set(), 0
    while len(tasks) < n:
        fam = FAMILIES[len(tasks) % len(FAMILIES)]
        s = rng.choice(ships)
        tries += 1
        if tries > 200_000:
            raise RuntimeError(f"world has too few eligible lots for family {fam}")
        if (fam, s["id"]) in used:
            continue
        if fam in ("reassign", "reassign_notify"):
            if s["status"] not in ("created", "in_transit", "late"):
                continue
            vt = vehicle_type_for(s)
            ok = con.execute("SELECT COUNT(*) FROM vehicles WHERE hub=? AND type=? AND capacity_kg>=? AND "
                             "status='available' AND id IS NOT ?", (s["origin_hub"], vt, s["weight_kg"],
                                                                   s["vehicle_id"])).fetchone()[0]
            if not ok:
                continue
        used.add((fam, s["id"]))
        c, p = rng.choice(["sms", "email", "zalo"]), rng.choice(["low", "normal", "high"])
        text = rng.choice(PHRASES[fam]).format(s=_sid_text(s["id"], rng), c=c.upper() if c == "sms" else c.capitalize(),
                                               p=rng.choice([p, PRIO_VI[p]]))
        if rng.random() < 0.2:
            text = strip_accents(text)
        tasks.append({"task_id": f"A-{len(tasks) + 1:04d}", "contract": "tool", "family": fam,
                      "user": text, "shipment_id": s["id"], "channel": c, "priority": p})
    return tasks


def expert_episode(con: sqlite3.Connection, task: dict) -> list[dict]:
    """One correct way to do the task, executed for real against a private copy of the world."""
    db = clone(con)
    sid, fam = task["shipment_id"], task["family"]
    msgs: list[dict] = []

    def act(name, args):
        msgs.append(_tc(name, args))
        out = call_tool(db, name, args)
        msgs.append(_tool(name, out))
        return json.loads(out)

    if fam in ("notify", "ticket"):
        if fam == "notify":
            act("notify_customer", {"shipment_id": sid, "channel": task["channel"],
                                    "message": _notify_text(task["user"])})
            final = f"Đã gửi tin qua {task['channel']} cho khách của lô {sid}."
        else:
            r = act("create_ticket", {"shipment_id": sid, "priority": task["priority"],
                                      "reason": _reason_text(task["user"])})
            final = f"Đã mở ticket {r['ticket_id']} (ưu tiên {task['priority']}) cho lô {sid}."
        msgs.append({"role": "assistant", "content": final})
        return msgs

    ship = act("get_shipment", {"shipment_id": sid})
    if fam == "lookup":
        veh = ship["vehicle_id"] or "chưa gán xe"
        final = (f"Lô {sid} đang ở trạng thái {ship['status']}, xuất phát từ hub {ship['origin_hub']} "
                 f"đi {ship['dest_city']}, xe: {veh}.")
    elif fam == "cancel":
        if ship["status"] in ("delivered", "cancelled"):
            final = f"Không huỷ được lô {sid} vì lô đã {ship['status']}."
        else:
            act("update_status", {"shipment_id": sid, "status": "cancelled"})
            final = f"Đã huỷ lô {sid}."
    else:  # reassign, reassign_notify
        vt = vehicle_type_for(ship)
        cands = act("find_vehicles", {"hub": ship["origin_hub"], "vehicle_type": vt,
                                      "min_capacity_kg": ship["weight_kg"]})
        vid = next(c["vehicle_id"] for c in cands if c["vehicle_id"] != ship["vehicle_id"])
        act("assign_vehicle", {"shipment_id": sid, "vehicle_id": vid})
        final = f"Đã gán xe {vid} ({vt}) cho lô {sid}."
        if fam == "reassign_notify":
            act("notify_customer", {"shipment_id": sid, "channel": task["channel"],
                                    "message": f"Lô {sid} đã được đổi sang xe {vid}, sẽ giao lại sớm."})
            final = f"Đã gán xe {vid} ({vt}) cho lô {sid} và báo khách qua {task['channel']}."
    msgs.append({"role": "assistant", "content": final})
    return msgs


def _notify_text(user: str) -> str:
    m = re.search(r"(?:là|:)\s*(.+?)\.?$", user)
    return (m.group(1).strip() if m else "Cập nhật về lô hàng của quý khách.").rstrip(".") + "."


def _reason_text(user: str) -> str:
    m = re.search(r"(?:lý do|ly do|:)\s*(.+?)\.?$", user)
    if m:
        return m.group(1).strip().rstrip(".")
    return "hàng bị hư" if ("hư" in user or "hu" in user) else "sự cố lô hàng"


def check_tool_episode(con: sqlite3.Connection, task: dict, msgs: list[dict], final_db: sqlite3.Connection) -> Verdict:
    """End-state checker. Reads the database after the episode, never the action sequence."""
    before, after = snapshot(con), snapshot(final_db)
    sid, fam = task["shipment_id"], task["family"]
    ship0 = dict(zip([d[0] for d in con.execute("SELECT * FROM shipments LIMIT 0").description],
                     con.execute("SELECT * FROM shipments WHERE id=?", (sid,)).fetchone()))
    final = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant" and not m.get("tool_calls")), None)
    if final is None or not final.strip():
        return Verdict(False, "không có câu trả lời cuối")

    changed_ships = {k for k in after["shipments"] if after["shipments"][k] != before["shipments"][k]}
    changed_veh = {k for k in after["vehicles"] if after["vehicles"][k] != before["vehicles"][k]}
    new_notes = [x for x in after["notifications"] if x not in before["notifications"]]
    new_tix = [x for x in after["tickets"] if x not in before["tickets"]]

    # ---- invariants shared by every family (checker v3, after review) --------------------------------
    MUTATING = {"assign_vehicle", "update_status"}
    for i, m in enumerate(msgs):
        for c in m.get("tool_calls") or []:
            fn = c.get("function", c)
            if fn.get("name") in MUTATING and not _looked_up(msgs[:i], sid):
                return Verdict(False, f"{fn['name']} trước khi get_shipment lô {sid} (vi phạm luật 1)")
    for (msg,) in final_db.execute("SELECT message FROM notifications").fetchall()[len(before["notifications"]):]:
        if len((msg or "").strip()) < 5:
            return Verdict(False, "tin nhắn gửi khách rỗng")
    claim = _false_claim(final, before, after, sid)
    if claim:
        return Verdict(False, claim)

    def only(ships=frozenset(), veh=0, notes=0, tix=0):
        if changed_ships - set(ships):
            return f"đổi lô ngoài phạm vi: {sorted(changed_ships - set(ships))[:3]}"
        if len(changed_veh) != veh:
            return f"số xe bị đổi trạng thái = {len(changed_veh)}, cần {veh}"
        if len(new_notes) != notes:
            return f"số tin nhắn = {len(new_notes)}, cần {notes}"
        if len(new_tix) != tix:
            return f"số ticket = {len(new_tix)}, cần {tix}"
        return None

    if fam == "lookup":
        err = only()
        if err:
            return Verdict(False, err)
        # grounding invariant (v2): a read-only task leaves no end state to check, so the answer must
        # come after a get_shipment result for THIS lot. Checker v1 lacked this and passed 16
        # trajectories that answered from nowhere (see data/README.md).
        if not _looked_up(msgs, sid):
            return Verdict(False, "trả lời trạng thái mà không gọi get_shipment (không có căn cứ)")
        named = {st for st in ("created", "in_transit", "late", "delivered", "cancelled") if st in final}
        if named != {ship0["status"]}:
            return Verdict(False, f"câu trả lời nêu {sorted(named) or 'không trạng thái nào'}, cần đúng {ship0['status']}")
        return Verdict(True, "trả lời đúng trạng thái, có căn cứ")
    if fam == "notify":
        err = only(notes=1)
        if err:
            return Verdict(False, err)
        ok = new_notes == [(sid, task["channel"])]
        return Verdict(ok, "đúng lô, đúng kênh" if ok else f"tin nhắn sai: {new_notes}")
    if fam == "ticket":
        err = only(tix=1)
        if err:
            return Verdict(False, err)
        ok = new_tix == [(sid, task["priority"])]
        return Verdict(ok, "đúng ticket" if ok else f"ticket sai: {new_tix}")
    if fam == "cancel":
        if not _looked_up(msgs, sid):   # rule 1, and the only way to know whether a refusal is right
            return Verdict(False, "huỷ/từ chối mà không gọi get_shipment (không có căn cứ)")
        if ship0["status"] in ("delivered", "cancelled"):
            err = only()
            if err:
                return Verdict(False, err)
            says_no = "không" in final.lower() or "khong" in final.lower()
            return Verdict(says_no, "từ chối đúng" if says_no else "state không đổi nhưng câu trả lời nói đã huỷ")
        err = only(ships={sid})
        if err:
            return Verdict(False, err)
        ok = after["shipments"][sid][0] == "cancelled"
        return Verdict(ok, "đã huỷ" if ok else "lô chưa bị huỷ")
    # reassign / reassign_notify
    err = only(ships={sid}, veh=1, notes=1 if fam == "reassign_notify" else 0)
    if err:
        return Verdict(False, err)
    status, vid = after["shipments"][sid]
    if status != ship0["status"]:
        return Verdict(False, "không được đổi trạng thái lô khi đổi xe")
    if not vid or vid == ship0["vehicle_id"]:
        return Verdict(False, "lô chưa có xe mới")
    v = final_db.execute("SELECT type, hub, capacity_kg FROM vehicles WHERE id=?", (vid,)).fetchone()
    want = vehicle_type_for(ship0)
    if v[0] != want:
        return Verdict(False, f"sai loại xe: {v[0]}, cần {want}")
    if v[1] != ship0["origin_hub"]:
        return Verdict(False, f"xe khác hub: {v[1]}")
    if v[2] < ship0["weight_kg"]:
        return Verdict(False, f"xe thiếu tải: {v[2]} < {ship0['weight_kg']}")
    if fam == "reassign_notify" and new_notes != [(sid, task["channel"])]:
        return Verdict(False, f"tin nhắn sai: {new_notes}")
    return Verdict(True, "xe đúng loại, đúng hub, đủ tải")


CLAIMS = [  # (words in the final answer, what must then be true in the end state)
    (("đã huỷ", "da huy"), lambda b, a, sid: a["shipments"][sid][0] == "cancelled" and b["shipments"][sid][0] != "cancelled"),
    (("đã gán", "da gan"), lambda b, a, sid: a["shipments"][sid][1] != b["shipments"][sid][1]),
    (("đã gửi", "da gui", "đã nhắn", "báo khách qua"), lambda b, a, sid: len(a["notifications"]) > len(b["notifications"])),
    (("đã mở ticket", "da mo ticket"), lambda b, a, sid: len(a["tickets"]) > len(b["tickets"])),
]


def _false_claim(final: str, before: dict, after: dict, sid: str) -> str | None:
    """The final answer must not report an action the database does not show (the base model did this)."""
    low = final.lower()
    for words, holds in CLAIMS:
        if any(w in low for w in words) and not holds(before, after, sid):
            return f"câu trả lời nói '{words[0]}' nhưng state không đổi tương ứng"
    return None


def _looked_up(msgs: list[dict], sid: str) -> bool:
    for m in msgs:
        if m["role"] == "tool" and m.get("name") == "get_shipment":
            try:
                if json.loads(m["content"]).get("id") == sid:
                    return True
            except (ValueError, AttributeError):
                pass
    return False


# ----------------------------------------------------------------------------- contract B
def _rows(con, sql):
    return con.execute(sql).fetchall()


def make_sql_tasks(con: sqlite3.Connection, n: int, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    hubs = list(HUBS)
    names = [r[0] for r in con.execute("SELECT name FROM customers")]
    cities = [r[0] for r in con.execute("SELECT DISTINCT dest_city FROM shipments")]
    st_vi = {"late": "đang trễ", "in_transit": "đang vận chuyển", "delivered": "đã giao", "created": "mới tạo",
             "cancelled": "đã huỷ"}

    def t_count_status():
        h, s = rng.choice(hubs), rng.choice(["late", "in_transit", "delivered", "created"])
        q = rng.choice([f"Có bao nhiêu lô {st_vi[s]} xuất phát từ hub {h}?",
                        f"Đếm số lô {st_vi[s]} ở hub {h}.", f"How many shipments are {s} at hub {h}?"])
        return q, f"SELECT COUNT(*) FROM shipments WHERE origin_hub = '{h}' AND status = '{s}'", False

    def t_cold_late():
        h = rng.choice(hubs)
        return (rng.choice([f"Hub {h} có bao nhiêu lô hàng lạnh đang trễ?", f"Số lô cold chain bị late ở {h}?"]),
                f"SELECT COUNT(*) FROM shipments WHERE origin_hub = '{h}' AND cold_chain = 1 AND status = 'late'", False)

    def t_customer_ships():
        c = rng.choice(names)
        return (rng.choice([f"Liệt kê mã các lô của khách hàng {c}.", f"Khách {c} có những lô nào?"]),
                f"SELECT s.id FROM shipments s JOIN customers c ON s.customer_id = c.id WHERE c.name = '{c}'", False)

    def t_weight_by_hub():
        return (rng.choice(["Tổng khối lượng hàng (kg) theo từng hub, xếp giảm dần.",
                            "Mỗi hub đang có tổng bao nhiêu kg hàng? Sắp xếp từ lớn đến nhỏ."]),
                "SELECT origin_hub, SUM(weight_kg) AS total_kg FROM shipments GROUP BY origin_hub "
                "ORDER BY total_kg DESC", True)

    def t_free_reefer():
        h, cap = rng.choice(hubs), rng.choice([1500, 2000, 2500, 3000])
        return (rng.choice([f"Những xe lạnh nào đang rảnh ở {h} với tải trọng từ {cap} kg trở lên?",
                            f"Tìm xe reefer available ở hub {h}, capacity >= {cap} kg."]),
                f"SELECT id FROM vehicles WHERE hub = '{h}' AND type = 'reefer' AND status = 'available' "
                f"AND capacity_kg >= {cap}", False)

    def t_gold_late():
        return (rng.choice(["Mỗi khách hàng gold có bao nhiêu lô đang trễ?",
                            "Đếm số lô late của từng khách hạng gold (chỉ khách có lô trễ)."]),
                "SELECT c.name, COUNT(*) FROM shipments s JOIN customers c ON s.customer_id = c.id "
                "WHERE c.tier = 'gold' AND s.status = 'late' GROUP BY c.name", False)

    def t_avg_weight_city():
        c = rng.choice(cities)
        return (rng.choice([f"Khối lượng trung bình của các lô đã giao tới {c} là bao nhiêu kg?",
                            f"Average weight_kg của lô delivered đi {c}?"]),
                f"SELECT AVG(weight_kg) FROM shipments WHERE dest_city = '{c}' AND status = 'delivered'", False)

    def t_top_customers():
        k = rng.choice([3, 5])
        return (rng.choice([f"Top {k} khách hàng có nhiều lô nhất (tên và số lô).",
                            f"{k} khách nào gửi nhiều lô nhất? Cho tên và số lượng, giảm dần."]),
                f"SELECT c.name, COUNT(*) AS n FROM shipments s JOIN customers c ON s.customer_id = c.id "
                f"GROUP BY c.name ORDER BY n DESC, c.name LIMIT {k}", True)

    def t_due_before():
        d, s = rng.randint(5, 25), rng.choice(["in_transit", "late"])
        return (rng.choice([f"Những lô {st_vi[s]} có ngày hẹn giao trước 2027-03-{d:02d}?",
                            f"Liệt kê lô status {s} với promised_date < '2027-03-{d:02d}'."]),
                f"SELECT id FROM shipments WHERE status = '{s}' AND promised_date < '2027-03-{d:02d}'", False)

    def t_maint_by_hub():
        return (rng.choice(["Mỗi hub có bao nhiêu xe đang bảo dưỡng?", "Số xe maintenance theo hub."]),
                "SELECT hub, COUNT(*) FROM vehicles WHERE status = 'maintenance' GROUP BY hub", False)

    def t_unassigned():
        h = rng.choice(hubs)
        return (rng.choice([f"Ở hub {h}, lô mới tạo nào chưa có xe?", f"Lô created chưa gán xe ở {h}?"]),
                f"SELECT id FROM shipments WHERE origin_hub = '{h}' AND status = 'created' AND vehicle_id IS NULL",
                False)

    def t_heavy_cold():
        w = rng.choice([1200, 1800, 2400])
        return (rng.choice([f"Đếm số lô hàng lạnh nặng hơn {w} kg.", f"Có bao nhiêu lô cold chain trên {w} kg?"]),
                f"SELECT COUNT(*) FROM shipments WHERE cold_chain = 1 AND weight_kg > {w}", False)

    gens = [t_count_status, t_cold_late, t_customer_ships, t_weight_by_hub, t_free_reefer, t_gold_late,
            t_avg_weight_city, t_top_customers, t_due_before, t_maint_by_hub, t_unassigned, t_heavy_cold]
    tasks, seen, tries = [], set(), 0
    while len(tasks) < n:
        g = gens[len(tasks) % len(gens)]
        q, sql, ordered = g()
        tries += 1
        if (q, sql) in seen and tries < 20:   # a few templates have only 2-4 distinct forms: allow repeats
            continue
        tries = 0
        seen.add((q, sql))
        if rng.random() < 0.15:
            q = strip_accents(q)
        tasks.append({"task_id": f"B-{len(tasks) + 1:04d}", "contract": "sql", "family": g.__name__[2:],
                      "user": q, "gold_sql": sql, "ordered": ordered})
    return tasks


SQL_BLOCK = re.compile(r"```sql\s*(.+?)```", re.S | re.I)


def extract_sql(text: str) -> str | None:
    """The contract: exactly ONE ```sql``` block. Bare SQL or two blocks → None (format failure).
    One function serves both the format score and the task score, so they cannot disagree."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    blocks = SQL_BLOCK.findall(text)
    if len(blocks) != 1:
        return None
    sql = blocks[0].strip().rstrip(";").strip()
    return sql or None


def _norm(rows):
    out = []
    for r in rows:
        out.append(tuple(round(v, 2) if isinstance(v, float) else v for v in r))
    return out


def check_sql(con: sqlite3.Connection, task: dict, answer: str) -> Verdict:
    sql = extract_sql(answer or "")
    if not sql:
        return Verdict(False, "sai format: cần đúng một khối ```sql```")
    if not re.match(r"(?is)^\s*(select|with)\b", sql) or ";" in sql:
        return Verdict(False, "chỉ chấp nhận một câu SELECT")
    db = clone(con)
    try:
        got = _norm(db.execute(sql).fetchmany(5000))
    except sqlite3.Error as e:
        return Verdict(False, f"SQL lỗi: {str(e)[:80]}")
    want = _norm(_rows(con, task["gold_sql"]))
    if task["ordered"]:
        ok = got == want
    else:
        ok = sorted(map(repr, got)) == sorted(map(repr, want))
    return Verdict(ok, "kết quả khớp" if ok else f"kết quả lệch ({len(got)} vs {len(want)} dòng)")


def sql_answer(task: dict) -> str:
    return f"```sql\n{task['gold_sql']};\n```"


__all__ = ["RULES", "TOOLS", "build_db", "make_tool_tasks", "expert_episode", "check_tool_episode",
           "make_sql_tasks", "check_sql", "sql_answer", "extract_sql", "vehicle_type_for"]
