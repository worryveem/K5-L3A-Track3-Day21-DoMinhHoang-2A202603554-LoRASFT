"""LogiX-VN mini world: one SQLite database, six tools, nothing else.

LogiX-VN is a fictional logistics company used across Track 3 (N16-N30). Every row here is
synthetic and generated from a seed, so the same seed always rebuilds the same world.

The world is small on purpose: an agent's action changes rows, and a checker reads the rows
afterwards. That is the whole N19 idea ("chấm world state cuối, không khớp chuỗi action").
"""
from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass

HUBS = {  # code -> city
    "HN1": "Hà Nội", "HP1": "Hải Phòng", "DN1": "Đà Nẵng",
    "HCM1": "TP.HCM", "HCM2": "TP.HCM", "CT1": "Cần Thơ",
}
CITIES = ["Hà Nội", "Hải Phòng", "Đà Nẵng", "TP.HCM", "Cần Thơ", "Huế", "Nha Trang", "Vinh"]
STATUSES = ["created", "in_transit", "late", "delivered", "cancelled"]
VEHICLE_TYPES = ["van", "truck", "reefer"]          # reefer = xe lạnh
CHANNELS = ["sms", "email", "zalo"]
PRIORITIES = ["low", "normal", "high"]
CUSTOMER_NAMES = [
    "Minh Phát", "An Khang", "Hoà Bình", "Tân Việt", "Sao Mai", "Bình Minh", "Phú Gia", "Thịnh Vượng",
    "Kim Long", "Hải Âu", "Đông Á", "Nam Sơn", "Việt Xanh", "Hồng Hà", "Trường Thành", "Lộc Phát",
    "Thái Bình Dương", "Ngọc Lan", "Đại Dương", "Mekong Fresh", "Sông Hàn", "Bắc Việt", "Tây Nguyên",
    "Cửu Long", "Phương Đông", "Ánh Dương", "Hưng Thịnh", "Gia Huy", "Thành Công", "Vạn Xuân",
]

SCHEMA = """
CREATE TABLE hubs      (code TEXT PRIMARY KEY, city TEXT NOT NULL);
CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL, city TEXT NOT NULL);
CREATE TABLE vehicles  (id TEXT PRIMARY KEY, type TEXT NOT NULL, hub TEXT NOT NULL,
                        capacity_kg INTEGER NOT NULL, status TEXT NOT NULL);
CREATE TABLE shipments (id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, origin_hub TEXT NOT NULL,
                        dest_city TEXT NOT NULL, status TEXT NOT NULL, cold_chain INTEGER NOT NULL,
                        weight_kg INTEGER NOT NULL, promised_date TEXT NOT NULL, vehicle_id TEXT);
CREATE TABLE notifications (shipment_id TEXT, channel TEXT, message TEXT);
CREATE TABLE tickets   (id TEXT, shipment_id TEXT, priority TEXT, reason TEXT);
"""

# What the SQL contract may see: the four business tables (the two log tables are tool side effects).
SQL_SCHEMA_TEXT = """hubs(code TEXT PRIMARY KEY, city TEXT)
customers(id TEXT PRIMARY KEY, name TEXT, tier TEXT  -- 'standard' | 'gold', city TEXT)
vehicles(id TEXT PRIMARY KEY, type TEXT  -- 'van' | 'truck' | 'reefer', hub TEXT  -- hubs.code,
         capacity_kg INTEGER, status TEXT  -- 'available' | 'busy' | 'maintenance')
shipments(id TEXT PRIMARY KEY, customer_id TEXT  -- customers.id, origin_hub TEXT  -- hubs.code,
          dest_city TEXT, status TEXT  -- 'created' | 'in_transit' | 'late' | 'delivered' | 'cancelled',
          cold_chain INTEGER  -- 1 = hàng lạnh, weight_kg INTEGER, promised_date TEXT  -- 'YYYY-MM-DD',
          vehicle_id TEXT  -- vehicles.id hoặc NULL)"""


def build_db(seed: int = 21, path: str = ":memory:") -> sqlite3.Connection:
    """Build the whole world from a seed. Same seed, same rows, on every machine."""
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO hubs VALUES (?,?)", HUBS.items())

    customers = []
    for i, name in enumerate(CUSTOMER_NAMES, 1):
        customers.append((f"C-{i:03d}", name, "gold" if rng.random() < 0.3 else "standard", rng.choice(CITIES)))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

    vehicles, n = [], 0
    for hub in HUBS:
        for vtype, count in (("van", 6), ("truck", 4), ("reefer", 6)):
            for _ in range(count):
                n += 1
                cap = {"van": rng.choice([800, 1000, 1200]), "truck": rng.choice([3000, 5000, 8000]),
                       "reefer": rng.choice([1500, 2500, 4000])}[vtype]
                status = rng.choices(["available", "busy", "maintenance"], [0.55, 0.35, 0.10])[0]
                vehicles.append((f"XL-{n:02d}", vtype, hub, cap, status))
    con.executemany("INSERT INTO vehicles VALUES (?,?,?,?,?)", vehicles)

    shipments = []
    for i in range(1, 501):
        hub = rng.choice(list(HUBS))
        cold = 1 if rng.random() < 0.35 else 0
        status = rng.choices(STATUSES, [0.15, 0.35, 0.2, 0.25, 0.05])[0]
        weight = rng.choice([120, 250, 400, 600, 900, 1200, 1800, 2400, 3500])
        day = rng.randint(1, 28)
        vtype = "reefer" if cold else rng.choice(["van", "truck"])
        # active lots ride on a busy vehicle (one truck carries several lots); delivered lots keep the
        # vehicle that carried them, whatever it is doing now
        pool = [v for v in vehicles if v[2] == hub and v[1] == vtype]
        busy = [v for v in pool if v[4] == "busy"] or pool
        veh = None
        if status in ("in_transit", "late"):
            veh = rng.choice(busy)[0]
        elif status == "delivered":
            veh = rng.choice(pool)[0]
        shipments.append((f"LX-{i:04d}", rng.choice(customers)[0], hub, rng.choice(CITIES), status, cold,
                          weight, f"2027-03-{day:02d}", veh))
    con.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?,?,?)", shipments)
    # a vehicle carrying an active lot cannot also be available (only happens when a hub had no busy one)
    con.execute("UPDATE vehicles SET status='busy' WHERE id IN (SELECT vehicle_id FROM shipments "
                "WHERE status IN ('in_transit','late') AND vehicle_id IS NOT NULL)")
    con.commit()
    return con


def clone(con: sqlite3.Connection) -> sqlite3.Connection:
    """A private copy for one episode: the agent's writes never leak into another episode."""
    out = sqlite3.connect(":memory:")
    con.backup(out)
    return out


# ----------------------------------------------------------------------------- tools
TOOLS = [
    {"type": "function", "function": {
        "name": "get_shipment", "description": "Xem thông tin một lô hàng theo mã (LX-xxxx).",
        "parameters": {"type": "object", "properties": {
            "shipment_id": {"type": "string", "description": "Mã lô, ví dụ LX-0482"}},
            "required": ["shipment_id"]}}},
    {"type": "function", "function": {
        "name": "find_vehicles", "description": "Tìm xe đang rảnh (available) ở một hub, lọc theo loại xe và tải trọng tối thiểu.",
        "parameters": {"type": "object", "properties": {
            "hub": {"type": "string", "description": "Mã hub, ví dụ HCM2"},
            "vehicle_type": {"type": "string", "enum": VEHICLE_TYPES, "description": "reefer = xe lạnh"},
            "min_capacity_kg": {"type": "integer", "description": "Tải trọng tối thiểu (kg)"}},
            "required": ["hub", "vehicle_type", "min_capacity_kg"]}}},
    {"type": "function", "function": {
        "name": "assign_vehicle", "description": "Gán một xe cho lô hàng.",
        "parameters": {"type": "object", "properties": {
            "shipment_id": {"type": "string"}, "vehicle_id": {"type": "string", "description": "Mã xe, ví dụ XL-07"}},
            "required": ["shipment_id", "vehicle_id"]}}},
    {"type": "function", "function": {
        "name": "update_status", "description": "Đổi trạng thái lô hàng.",
        "parameters": {"type": "object", "properties": {
            "shipment_id": {"type": "string"},
            "status": {"type": "string", "enum": ["in_transit", "late", "delivered", "cancelled"]}},
            "required": ["shipment_id", "status"]}}},
    {"type": "function", "function": {
        "name": "notify_customer", "description": "Gửi tin cho khách hàng của một lô.",
        "parameters": {"type": "object", "properties": {
            "shipment_id": {"type": "string"}, "channel": {"type": "string", "enum": CHANNELS},
            "message": {"type": "string"}},
            "required": ["shipment_id", "channel", "message"]}}},
    {"type": "function", "function": {
        "name": "create_ticket", "description": "Mở ticket sự cố cho một lô hàng.",
        "parameters": {"type": "object", "properties": {
            "shipment_id": {"type": "string"}, "priority": {"type": "string", "enum": PRIORITIES},
            "reason": {"type": "string"}},
            "required": ["shipment_id", "priority", "reason"]}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


class ToolError(Exception):
    pass


def _ship(con, sid):
    row = con.execute("SELECT * FROM shipments WHERE id=?", (sid,)).fetchone()
    if row is None:
        raise ToolError(f"không tìm thấy lô {sid}")
    cols = [d[0] for d in con.execute("SELECT * FROM shipments LIMIT 0").description]
    return dict(zip(cols, row))


def call_tool(con: sqlite3.Connection, name: str, args: dict) -> str:
    """Run one tool against an episode's DB. Returns the JSON string the model will read."""
    try:
        if not isinstance(args, dict):
            raise ToolError("arguments phải là JSON object")
        if name == "notify_customer" and len(str(args.get("message") or "").strip()) < 5:
            raise ToolError("message không được rỗng")
        if name == "get_shipment":
            s = _ship(con, args.get("shipment_id"))
            return json.dumps(s, ensure_ascii=False)
        if name == "find_vehicles":
            hub, vtype = args.get("hub"), args.get("vehicle_type")
            try:
                cap = int(args.get("min_capacity_kg") or 0)
            except (TypeError, ValueError):
                raise ToolError("min_capacity_kg phải là số nguyên")
            if hub not in HUBS:
                raise ToolError(f"hub không hợp lệ: {hub}")
            if vtype not in VEHICLE_TYPES:
                raise ToolError(f"vehicle_type không hợp lệ: {vtype}")
            rows = con.execute(
                "SELECT id, type, capacity_kg FROM vehicles WHERE hub=? AND type=? AND capacity_kg>=? "
                "AND status='available' ORDER BY capacity_kg, id LIMIT 5", (hub, vtype, cap)).fetchall()
            return json.dumps([{"vehicle_id": r[0], "type": r[1], "capacity_kg": r[2]} for r in rows])
        if name == "assign_vehicle":
            s = _ship(con, args.get("shipment_id"))
            v = con.execute("SELECT id, type, hub, capacity_kg, status FROM vehicles WHERE id=?",
                            (args.get("vehicle_id"),)).fetchone()
            if v is None:
                raise ToolError(f"không tìm thấy xe {args.get('vehicle_id')}")
            if v[4] != "available":
                raise ToolError(f"xe {v[0]} không rảnh ({v[4]})")
            if s["status"] in ("delivered", "cancelled"):
                raise ToolError(f"lô {s['id']} đã {s['status']}, không gán xe được")
            con.execute("UPDATE vehicles SET status='busy' WHERE id=?", (v[0],))
            con.execute("UPDATE shipments SET vehicle_id=? WHERE id=?", (v[0], s["id"]))
            # The tool does NOT validate type/hub/capacity: like a real legacy API, it trusts the caller.
            # The checker is where those rules live.
            return json.dumps({"ok": True, "shipment_id": s["id"], "vehicle_id": v[0]})
        if name == "update_status":
            s = _ship(con, args.get("shipment_id"))
            new = args.get("status")
            if new not in ("in_transit", "late", "delivered", "cancelled"):
                raise ToolError(f"status không hợp lệ: {new}")
            if s["status"] in ("delivered", "cancelled"):
                raise ToolError(f"lô {s['id']} đã {s['status']}, không đổi được")
            con.execute("UPDATE shipments SET status=? WHERE id=?", (new, s["id"]))
            return json.dumps({"ok": True, "shipment_id": s["id"], "status": new})
        if name == "notify_customer":
            s = _ship(con, args.get("shipment_id"))
            if args.get("channel") not in CHANNELS:
                raise ToolError(f"channel không hợp lệ: {args.get('channel')}")
            con.execute("INSERT INTO notifications VALUES (?,?,?)",
                        (s["id"], args["channel"], str(args.get("message", ""))))
            return json.dumps({"ok": True, "sent_via": args["channel"]})
        if name == "create_ticket":
            s = _ship(con, args.get("shipment_id"))
            if args.get("priority") not in PRIORITIES:
                raise ToolError(f"priority không hợp lệ: {args.get('priority')}")
            n = con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
            tid = f"TK-{n:04d}"
            con.execute("INSERT INTO tickets VALUES (?,?,?,?)",
                        (tid, s["id"], args["priority"], str(args.get("reason", ""))))
            return json.dumps({"ok": True, "ticket_id": tid})
        raise ToolError(f"không có tool tên {name}")
    except ToolError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def snapshot(con: sqlite3.Connection) -> dict:
    """The parts of the world a checker compares (writes only touch these)."""
    return {
        "shipments": {r[0]: (r[1], r[2]) for r in con.execute("SELECT id, status, vehicle_id FROM shipments")},
        "vehicles": {r[0]: r[1] for r in con.execute("SELECT id, status FROM vehicles")},
        "notifications": sorted(con.execute("SELECT shipment_id, channel FROM notifications").fetchall()),
        "tickets": sorted(con.execute("SELECT shipment_id, priority FROM tickets").fetchall()),
    }


@dataclass
class Verdict:
    ok: bool
    reason: str

    def as_dict(self):
        return {"ok": self.ok, "reason": self.reason}
