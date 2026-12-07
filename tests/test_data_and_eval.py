import json

import pytest

from labkit import data, evaluate
from labkit.generate import Reply, parse
from logix.tasks import build_db, expert_episode


def test_pool_filters_and_dedupes():
    pool, rep = data.load_pool()
    assert rep["after_verdict_filter"] < rep["read"] and rep["after_dedupe"] <= rep["after_verdict_filter"]
    assert all(p["verdict"]["ok"] for p in pool)


def test_no_dev_or_test_task_reaches_training():
    pool, _ = data.load_pool()
    rows = [r for p in pool for r in data.decision_rows(p)]
    data.assert_no_leak(rows, data.load_tasks())
    bad = rows + [{"task_id": next(t["task_id"] for t in data.load_tasks() if t["split"] == "dev")}]
    with pytest.raises(AssertionError):
        data.assert_no_leak(bad, data.load_tasks())


def test_one_row_per_decision_ends_with_assistant():
    pool, _ = data.load_pool()
    t = next(p for p in pool if p["contract"] == "tool" and len(p["messages"]) == 7)
    rows = data.decision_rows(t)
    assert len(rows) == 4 and all(r["messages"][-1]["role"] == "assistant" for r in rows)


def test_parse_tool_calls():
    r = parse('<tool_call>\n{"name": "get_shipment", "arguments": {"shipment_id": "LX-0001"}}\n</tool_call>')
    assert r.tool_calls == [{"name": "get_shipment", "arguments": {"shipment_id": "LX-0001"}}] and not r.malformed
    assert parse("<tool_call>{not json}</tool_call>").malformed
    assert parse("<think>x</think>Xong.").text == "Xong."


class ReplayBackend:
    """Replays the expert's decisions: should score 1.0. With `lazy`, answers without acting: 0.0."""
    name, label = "fake", "fake"

    def __init__(self, lazy=False):
        self.world, self.lazy = build_db(), lazy
        self.tasks = {t["user"]: t for t in data.load_tasks()}

    def chat(self, batch, contract, **kw):
        out = []
        for msgs in batch:
            t = self.tasks[msgs[1]["content"]]
            if contract == "sql":
                out.append(Reply(text=f"```sql\n{t['gold_sql']}\n```", prompt_tokens=100, completion_tokens=20))
                continue
            gold = [m for m in expert_episode(self.world, t) if m["role"] == "assistant"]
            n_done = sum(1 for m in msgs if m["role"] == "assistant")
            m = gold[-1] if self.lazy else gold[n_done]
            if m.get("tool_calls"):
                fn = m["tool_calls"][0]["function"]
                out.append(Reply(text="", tool_calls=[{"name": fn["name"], "arguments": fn["arguments"]}],
                                 prompt_tokens=900, completion_tokens=30))
            else:
                out.append(Reply(text=m["content"], prompt_tokens=900, completion_tokens=20))
        return out


def dev(c, n=12):
    return [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == c][:n]


def test_replayed_expert_scores_one():
    for c in ("tool", "sql"):
        r = evaluate.run(ReplayBackend(), dev(c), c, k=2, progress=False)
        assert r["pass1"] == 1.0 and r["pass_k"] == 1.0 and r["format"] == 1.0, r["failures"]


def test_lazy_model_scores_low_and_tokens_count_failures():
    r = evaluate.run(ReplayBackend(lazy=True), dev("tool"), "tool", k=2, progress=False)
    assert r["pass_k"] < 0.5
    assert r["tokens_per_solved"] is None or r["tokens_per_solved"] > 920


def test_pass_k_is_all_trials():
    class Flaky(ReplayBackend):
        n = 0

        def chat(self, batch, contract, **kw):
            replies = super().chat(batch, contract, **kw)
            for r in replies:
                Flaky.n += 1
                if Flaky.n % 2 == 0:
                    r.text = "```sql\nSELECT 0\n```"
            return replies
    r = evaluate.run(Flaky(), dev("sql", 10), "sql", k=2, progress=False, batch_size=1)
    assert r["pass1"] == 0.5 and r["pass_k"] == 0.0
