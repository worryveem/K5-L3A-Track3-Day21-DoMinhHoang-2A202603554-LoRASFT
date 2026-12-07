"""Every prompt the lab sends lives here, and only here.

Why one file: in the previous version of this lab, training built its prompt in one place and evaluation
in another. They drifted apart, every adapter scored 0.000 while its loss curve looked perfect, and
nothing raised an error (old lab, finding F-31). Training rows and evaluation requests are now built
from the same functions, and `labkit.data.prompt_alignment()` proves it on a real row.

Prompt modes for the base model (the strongest prompting baseline is whichever scores best on dev):
  zero  rules + tool schemas / SQL schema, no examples
  few   + K worked examples in the system prompt   (default K = 4)
  many  + 3K examples                              (many-shot ICL, arXiv:2404.11018)
The adapted model is trained AND evaluated in mode "zero": the examples move into the weights,
the rules and schemas stay in the prompt because they are the contract.
"""
from __future__ import annotations

import json
import random

from logix.tasks import RULES
from logix.world import SQL_SCHEMA_TEXT, TOOLS

SYSTEM_TOOL = "Bạn là Trợ lý Vận hành của LogiX-VN (công ty hư cấu). Bạn làm việc bằng cách gọi tool.\n\n" + RULES
SYSTEM_SQL = (
    "Bạn viết SQL (SQLite) cho cơ sở dữ liệu vận hành của LogiX-VN (công ty hư cấu).\n"
    "Schema:\n" + SQL_SCHEMA_TEXT + "\n\n"
    "Trả lời bằng đúng một câu SELECT trong khối ```sql```, không giải thích."
)
MODES = ("zero", "few", "many")
FEW_K = 4


def _render_example_tool(traj: dict) -> str:
    lines = [f"Người dùng: {traj['user']}"]
    for m in traj["messages"]:
        if m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            call = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, ensure_ascii=False)
            lines.append(f"Trợ lý: <tool_call>\n{call}\n</tool_call>")
        elif m["role"] == "tool":
            lines.append(f"Kết quả tool: {m['content']}")
        else:
            lines.append(f"Trợ lý: {m['content']}")
    return "\n".join(lines)


def _render_example_sql(traj: dict) -> str:
    return f"Câu hỏi: {traj['user']}\n{traj['messages'][-1]['content']}"


def pick_examples(pool: list[dict], contract: str, k: int, seed: int = 0) -> list[dict]:
    """K training examples, spread over families so the prompt covers every kind of task.

    Only PASS trajectories from the TRAIN split are eligible (pool passed in is already filtered).
    """
    rng = random.Random(seed)
    by_fam: dict[str, list[dict]] = {}
    for t in pool:
        if t["contract"] == contract:
            by_fam.setdefault(t.get("family", "?"), []).append(t)
    fams = sorted(by_fam)
    for f in fams:
        rng.shuffle(by_fam[f])
    out, i = [], 0
    while len(out) < k and any(by_fam.values()):
        f = fams[i % len(fams)]
        if by_fam[f]:
            out.append(by_fam[f].pop())
        i += 1
    return out


def system_prompt(contract: str, mode: str = "zero", examples: list[dict] | None = None) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    base = SYSTEM_TOOL if contract == "tool" else SYSTEM_SQL
    if mode == "zero" or not examples:
        return base
    render = _render_example_tool if contract == "tool" else _render_example_sql
    shots = "\n\n".join(f"### Ví dụ {i + 1}\n{render(e)}" for i, e in enumerate(examples))
    return f"{base}\n\n## Ví dụ đã làm đúng\n{shots}"


def tools_for(contract: str):
    """The tool schemas the chat template injects. SQL has none."""
    return TOOLS if contract == "tool" else None


def chat_kwargs() -> dict:
    """Template switches used for BOTH training and inference. Qwen3: non-thinking mode."""
    return {"enable_thinking": False}
