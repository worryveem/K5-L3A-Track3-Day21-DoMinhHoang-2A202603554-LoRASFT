"""Free track: formats, scorers, split, overlap, generic mask, evaluation shape. CPU only, no model download
except the tokenizer tests (skipped when the Qwen3 tokenizer is unavailable)."""
import json

import pytest

from labkit import custom
from labkit.generate import Reply


# ------------------------------------------------------------------ formats
def test_record_shapes_normalise_to_messages():
    a = custom.to_messages({"prompt": "p", "completion": "c", "system": "s"})
    assert [m["role"] for m in a["messages"]] == ["system", "user", "assistant"]
    b = custom.to_messages({"instruction": "dịch", "input": "hello", "output": "xin chào"})
    assert b["messages"][0]["content"] == "dịch\n\nhello" and b["messages"][1]["content"] == "xin chào"
    c = custom.to_messages({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "group": "g1"})
    assert c["group"] == "g1"
    with pytest.raises(ValueError):
        custom.to_messages({"question": "?"})
    with pytest.raises(ValueError):
        custom.to_messages({"messages": [{"role": "bot", "content": "x"}]})


def test_bench_from_dataset_lines_uses_last_assistant_as_reference(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        {"id": "1", "prompt": "2+2?", "completion": "4"},
        {"id": "2", "prompt": "thủ đô?", "reference": ["Hà Nội", "Ha Noi"], "scorer": "contains"}]), encoding="utf-8")
    b = custom.Bench(str(p))
    assert b.items[0]["reference"] == "4" and b.items[0]["messages"][-1]["role"] == "user"
    assert b.items[1]["scorer"] == "contains"
    p.write_text(json.dumps({"id": "1", "prompt": "a"}) + "\n" + json.dumps({"id": "1", "prompt": "b"}))
    with pytest.raises(SystemExit):
        custom.Bench(str(p))


# ------------------------------------------------------------------ scorers
@pytest.mark.parametrize("scorer,out,ref,want", [
    ("exact", "  Hà Nội. ", "hà nội", 1), ("exact", "Hà Nội là thủ đô", "Hà Nội", 0),
    ("contains", "Đáp án: Hà Nội", ["Huế", "Hà Nội"], 1),
    ("regex", "mã ĐH-0042 đã tạo", r"ĐH-\d{4}", 1),
    ("number", "Tổng là 1,234.5 đồng", 1234.5, 1), ("number", "khoảng 12 rồi 13", 12, 0),
    ("choice", "B. vì ...", "B", 1), ("choice", "Đáp án C", "B", 0),
    ("json", 'kết quả ```json\n{"a": 1, "b": "X", "c": 3}\n```', {"a": 1, "b": "x"}, 1),
    ("json", '{"a": 2}', '{"a": 1}', 0), ("json", "không có json", {"a": 1}, 0),
])
def test_scorers(scorer, out, ref, want):
    assert custom.SCORERS[scorer](out, ref) == want


def test_tool_call_and_chrf():
    r = Reply(text="", tool_calls=[{"name": "convert", "arguments": {"amount": 5, "src": "USD", "dst": "VND"}}])
    assert custom.s_tool_call(r, {"name": "convert", "arguments": {"src": "USD"}}) == 1
    assert custom.s_tool_call(r, {"name": "other"}) == 0
    assert custom.chrf("xin chào bạn", "xin chào bạn") == pytest.approx(1.0)
    assert 0 < custom.chrf("xin chào", "xin chào bạn") < 1


# ------------------------------------------------------------------ split + overlap
def test_split_keeps_groups_together():
    rows = [custom.to_messages({"prompt": f"q{i}", "completion": "a", "group": f"g{i % 7}"}) for i in range(70)]
    tr, dv = custom.split(rows, 0.3)
    assert {r["group"] for r in tr}.isdisjoint({r["group"] for r in dv}) and len(tr) + len(dv) == 70


def test_overlap_flags_exact_and_near_copies():
    train = [custom.to_messages({"prompt": "giao hàng tới Đà Nẵng trong hai ngày cho đơn số một trăm hai mươi ba nhé",
                                 "completion": "ok"})]
    items = [{"id": "e", "group": "x", "messages": [{"role": "user", "content": "Giao hàng tới Đà Nẵng trong hai ngày "
              "cho đơn số một trăm hai mươi ba nhé."}]},
             {"id": "n", "group": "y", "messages": [{"role": "user", "content": "giao hàng tới Đà Nẵng trong hai ngày "
              "cho đơn số một trăm hai mươi ba nhé, cảm ơn"}]},
             {"id": "f", "group": "z", "messages": [{"role": "user", "content": "một câu hoàn toàn khác"}]}]
    ov = custom.overlap(train, items)
    assert (ov["exact"], ov["near"]) == (1, 1)


# ------------------------------------------------------------------ evaluation with a fake backend
class Fake:
    name, label = "fake", "fake"

    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def chat(self, batch, contract, temperature=0.0, max_new_tokens=160, seed=0, tools="auto"):
        self.seen += batch
        return [self.answer(m) for m in batch]


def _bench(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text("\n".join(json.dumps({"id": str(i), "system": "S", "prompt": f"{i}+1?", "reference": i + 1,
                                       "scorer": "number"}) for i in range(4)))
    return custom.Bench(str(p))


def test_evaluate_shape_and_pass_k(tmp_path):
    b = _bench(tmp_path)
    good = Fake(lambda m: Reply(text=str(int(m[-1]["content"].split("+")[0]) + 1), prompt_tokens=10, completion_tokens=1))
    r = custom.evaluate(good, b, b.items, k=3, progress=False)
    assert r["pass_k"] == 1 and r["pass1"] == 1 and r["task_ids"] == ["0", "1", "2", "3"]
    assert r["tokens_per_solved"] == 11 and len(r["trials"]) == 12
    bad = Fake(lambda m: Reply(text="0"))
    assert custom.evaluate(bad, b, b.items, k=2, progress=False)["pass_k"] == 0


def test_few_shot_goes_after_system_as_real_turns(tmp_path):
    b = _bench(tmp_path)
    train = [custom.to_messages({"prompt": "9+1?", "completion": "10"})]
    shots = custom.few_shot_messages(train, 4)
    f = Fake(lambda m: Reply(text="x"))
    custom.evaluate(f, b, b.items[:1], mode="few", shots=shots, k=1, progress=False)
    assert [m["role"] for m in f.seen[0]] == ["system", "user", "assistant", "user"]


def test_episode_benchmark_runs_multi_turn():
    from pathlib import Path
    b = custom.Bench(str(Path(__file__).resolve().parents[1] / "examples/free/bench_episode.py"))

    def ans(m):
        if m[-1]["role"] == "tool":
            return Reply(text=f"Được {m[-1]['content']}")
        it = next(i for i in b.items if i["messages"][-1]["content"] == m[-1]["content"])
        return Reply(text="", tool_calls=[{"name": "convert", "arguments": {"amount": it["amount"], "src": it["src"], "dst": it["dst"]}}])
    r = custom.evaluate(Fake(ans), b, b.items[:2], k=1, progress=False)
    assert r["pass_k"] == 1


# ------------------------------------------------------------------ generic mask (real tokenizer)
@pytest.fixture(scope="module")
def tok():
    tr = pytest.importorskip("transformers")
    try:
        return tr.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def test_generic_mask_supervises_only_assistant_turns(tok):
    from labkit import data
    ds = [custom.to_messages({"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"},
                                           {"role": "user", "content": "x3?"}, {"role": "assistant", "content": "12"}]})]
    last = [[t for t, s in data.segments(custom.build_example(tok, r)) if s] for r in custom.rows_for_training(ds, "last")]
    assert last == [["4<|im_end|>"], ["12<|im_end|>"]]
    allr = custom.rows_for_training(ds, "all-assistant")
    assert [t for t, s in data.segments(custom.build_example(tok, allr[0])) if s] == ["4<|im_end|>", "12<|im_end|>"]
