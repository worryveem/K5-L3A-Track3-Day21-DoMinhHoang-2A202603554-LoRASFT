#!/usr/bin/env python3
"""Step 1 · Mask audit (15′). Print what the loss will be computed on, BEFORE any training.

    python steps/1_mask_audit.py            # a multi-step tool-call row (default)
    python steps/1_mask_audit.py --task A-0002 --step 2 --mode everything
    python steps/1_mask_audit.py --data my.jsonl --split 0.15 --scorer json    # free track
    python steps/1_mask_audit.py --data data/custom/train.jsonl --bench my_bench.py

Writes submission/mask_audit.md (your deliverable) and results/mask_audit.json.
Green = supervised (carries loss). Grey = context (seen, not scored). Read the grey part: the tool results
must be in it.
"""
import argparse
import json

from _common import BOLD, END, GREEN, GREY, ROOT, banner
from transformers import AutoTokenizer

from labkit import data

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--task", help="task_id of a training trajectory (default: first 4-decision tool task)")
ap.add_argument("--step", type=int, help="which decision of that task (default: the last)")
ap.add_argument("--mode", default="decision", choices=data.MASK_MODES)
# free track
ap.add_argument("--data", help="free track: your dataset (JSONL / hf:…) → audit it instead of LogiX")
ap.add_argument("--bench", help="free track: your benchmark (JSONL or .py) → held-out overlap check")
ap.add_argument("--split", type=float, help="free track: carve this share of GROUPS out as data/custom/dev.jsonl")
ap.add_argument("--scorer", default="exact", help="free track: default scorer for bench items (see labkit/custom.py)")
ap.add_argument("--mask", default="last", choices=["last", "all-assistant"])
ap.add_argument("--row", type=int, default=0, help="free track: which row to print")
ap.add_argument("--max-length", type=int, default=1536)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
if a.data:
    import _free_audit
    _free_audit.run(a, tok)
    raise SystemExit(0)
pool, report = data.load_pool()
traj = next((p for p in pool if (p["task_id"] == a.task if a.task else p["contract"] == "tool" and len(p["messages"]) == 7)), None)
if traj is None:
    raise SystemExit(f"không tìm thấy task {a.task} trong pool đã lọc (task phải thuộc split train và có verdict PASS)")
rows = data.decision_rows(traj)
# default: the last decision that is a TOOL CALL (the contract we audit), not the closing sentence
default = max((r for r in rows if r["messages"][-1].get("tool_calls")), key=lambda r: r["step"], default=rows[-1])
if a.step and not 1 <= a.step <= len(rows):
    raise SystemExit(f"task {traj['task_id']} có {len(rows)} quyết định: --step phải từ 1 đến {len(rows)}")
row = rows[a.step - 1] if a.step else default
ex = data.build_example(tok, row, mask_mode=a.mode)

banner(f"{traj['task_id']} · decision {row['step']}/{len(rows)} · mask mode = {a.mode}")
print(f"user: {traj['user']}\n")
segs = data.segments(ex)
for text, sup in segs:
    show = text if sup or len(text) < 400 else text[:180] + f" …[{len(text) - 360} ký tự]… " + text[-180:]
    print((GREEN if sup else GREY) + show + END, end="")
print("\n")
sup_text = data.supervised_text(tok, ex)
counts = {m: data.build_example(tok, row, mask_mode=m).n_supervised for m in data.MASK_MODES}
align = data.prompt_alignment(tok, row)
pos = data.position_check(tok, traj)
tool_results_supervised = any(sup and "<tool_response>" in t for t, sup in segs)

banner("Kiểm tra")
checks = {
    "supervised tokens": f"{ex.n_supervised} / {len(ex.input_ids)} ({100 * ex.n_supervised / len(ex.input_ids):.1f}%)",
    "supervised text starts": repr(sup_text[:40]),
    "supervised text ends with <|im_end|>": sup_text.rstrip().endswith("<|im_end|>"),
    "tool results supervised?": tool_results_supervised,
    "eval prompt is a prefix of the training text": align["ok"],
    "per mode": counts,
    "whole-trajectory render: turns whose inference prompt is a prefix": f"{sum(p['inference_prompt_is_prefix'] for p in pos)}/{len(pos)}",
}
for k, v in checks.items():
    print(f"  {k}: {BOLD}{v}{END}")

if a.mode == "decision":
    assert not tool_results_supervised, "tool results must never carry loss"
    assert sup_text.rstrip().endswith("<|im_end|>"), "the decision must end with the stop token"
    assert align["ok"], "the inference prompt must be a prefix of the training text"

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "mask_audit.json").write_text(json.dumps(
    {"task_id": traj["task_id"], "step": row["step"], "mode": a.mode, "n_tokens": len(ex.input_ids),
     "n_supervised": ex.n_supervised, "supervised_text": sup_text, "per_mode": counts,
     "prompt_alignment_ok": align["ok"], "position_check": pos, "pool_report": report},
    ensure_ascii=False, indent=1), encoding="utf-8")

md = ROOT / "submission" / "mask_audit.md"
md.parent.mkdir(exist_ok=True)
if a.mode == "decision" and (not md.exists() or "<!-- auto -->" in md.read_text(encoding="utf-8")):
    excluded = [t for t, s in segs if not s and t.strip()]
    md.write_text(f"""<!-- auto --> (bước 1 tự sinh file này; viết phần nhận xét của bạn ở cuối rồi xoá dòng auto)
# Mask audit · {traj['task_id']} · decision {row['step']}/{len(rows)}

Người dùng: {traj['user']}

## Phần được tính loss ({ex.n_supervised} / {len(ex.input_ids)} token)

```text
{sup_text}
```

## Phần bị loại khỏi loss (trích)

```text
{excluded[-1][-600:] if excluded else ''}
```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | {tool_results_supervised} |
| Prompt lúc inference là prefix của text training | {align['ok']} |
| Số token supervised theo mode | {counts} |
| Render cả trajectory: số lượt có prefix đúng | {checks['whole-trajectory render: turns whose inference prompt is a prefix']} |

## Nhận xét của bạn

<!-- 3–5 câu: phần nào bị loại, vì sao tool result không được tính loss, điều gì xảy ra nếu dùng mode "everything". -->
""", encoding="utf-8")
    print(f"\nđã ghi {md.relative_to(ROOT)} · thêm nhận xét của bạn vào cuối file")
