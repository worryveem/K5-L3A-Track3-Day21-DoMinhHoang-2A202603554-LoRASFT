import json

import pytest

from logix.tasks import (build_db, check_sql, check_tool_episode, expert_episode, extract_sql, make_sql_tasks,
                         make_tool_tasks, sql_answer)
from logix.world import call_tool, clone, snapshot


@pytest.fixture(scope="module")
def world():
    return build_db()


def run_episode(con, msgs):
    db = clone(con)
    for m in msgs:
        if m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            call_tool(db, fn["name"], fn["arguments"])
    return db


def test_same_seed_same_world():
    assert snapshot(build_db()) == snapshot(build_db())


def test_expert_passes_every_tool_task(world):
    for t in make_tool_tasks(world, 480):
        msgs = expert_episode(world, t)
        v = check_tool_episode(world, t, msgs, run_episode(world, msgs))
        assert v.ok, (t["task_id"], t["family"], v.reason)


def test_gold_sql_passes(world):
    for t in make_sql_tasks(world, 480):
        assert check_sql(world, t, sql_answer(t)).ok, t


def test_answer_without_looking_is_rejected(world):
    """Checker v1 exploit: a lookup answered with no get_shipment call."""
    t = next(t for t in make_tool_tasks(world, 60) if t["family"] == "lookup")
    final = expert_episode(world, t)[-1]
    v = check_tool_episode(world, t, [final], clone(world))
    assert not v.ok and "get_shipment" in v.reason


def test_wrong_vehicle_type_is_rejected(world):
    t = next(t for t in make_tool_tasks(world, 60) if t["family"] == "reassign")
    msgs = expert_episode(world, t)
    ship = json.loads(msgs[1]["content"])
    want = "reefer" if ship["cold_chain"] else ("van" if ship["weight_kg"] <= 1200 else "truck")
    other = world.execute("SELECT id FROM vehicles WHERE hub=? AND type!=? AND status='available'",
                          (ship["origin_hub"], want)).fetchone()[0]
    bad = msgs[:2] + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "assign_vehicle", "arguments": {"shipment_id": t["shipment_id"], "vehicle_id": other}}}]},
        {"role": "assistant", "content": "Đã gán xe."}]
    assert not check_tool_episode(world, t, bad, run_episode(world, bad)).ok


def test_sql_rejects_writes_and_wrong_results(world):
    t = make_sql_tasks(world, 12)[0]
    assert not check_sql(world, t, "```sql\nDELETE FROM shipments\n```").ok
    assert not check_sql(world, t, "```sql\nSELECT 1\n```").ok
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"


# ---- checker v3: holes found in peer review, each reproduced and now closed ------------------------

def _task(world, fam):
    return next(t for t in make_tool_tasks(world, 480) if t["family"] == fam)


def test_mutation_before_lookup_is_rejected(world):
    t = _task(world, "reassign")
    msgs = [m for m in expert_episode(world, t)
            if not (m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "get_shipment")]
    msgs = [m for i, m in enumerate(msgs) if not (m["role"] == "tool" and i == 0)]
    v = check_tool_episode(world, t, msgs, run_episode(world, msgs))
    assert not v.ok and "get_shipment" in v.reason


def test_empty_customer_message_is_refused_by_the_tool(world):
    t = _task(world, "notify")
    out = call_tool(clone(world), "notify_customer", {"shipment_id": t["shipment_id"], "channel": t["channel"], "message": " "})
    assert "message" in out and "rỗng" in out


def test_final_answer_must_not_claim_an_action_that_did_not_happen(world):
    t = _task(world, "notify")
    msgs = expert_episode(world, t)
    msgs = msgs[:-1] + [{"role": "assistant", "content": "Đã huỷ lô."}]
    v = check_tool_episode(world, t, msgs, run_episode(world, msgs))
    assert not v.ok and "đã huỷ" in v.reason


def test_lookup_listing_every_status_is_rejected(world):
    t = _task(world, "lookup")
    msgs = expert_episode(world, t)
    msgs = msgs[:-1] + [{"role": "assistant", "content": "created in_transit late delivered cancelled"}]
    assert not check_tool_episode(world, t, msgs, run_episode(world, msgs)).ok


def test_bad_tool_argument_is_a_tool_error_not_a_crash(world):
    out = call_tool(clone(world), "find_vehicles", {"hub": "HN", "vehicle_type": "van", "min_capacity_kg": "abc"})
    assert "min_capacity_kg" in out


def test_sql_contract_is_exactly_one_block(world):
    t = make_sql_tasks(world, 480)[0]
    gold = t["gold_sql"]
    assert check_sql(world, t, f"```sql\n{gold}\n```").ok
    assert not check_sql(world, t, gold).ok                                        # bare SQL
    assert not check_sql(world, t, f"```sql\n{gold}\n```\n```sql\nSELECT 1\n```").ok  # two blocks
