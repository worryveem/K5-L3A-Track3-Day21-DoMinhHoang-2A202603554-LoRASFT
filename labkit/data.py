"""Trajectories → SFT rows → tokens + loss mask. Read this file before you train.

Three decisions live here; each one is a lecture point (N21 part 3–4).

1. ONE ROW PER DECISION. A trajectory with 4 assistant turns becomes 4 rows. Row i ends at assistant
   turn i; that turn is the only supervised span, earlier turns are context. Why not one row per
   trajectory? Because Qwen3's chat template renders the same assistant turn in two different ways:
   the LAST assistant turn gets an empty `<think>\\n\\n</think>\\n\\n` block, earlier ones do not.
   At inference every decision is generated as the last turn (after the generation prompt, which also
   writes the empty think block). Train on whole trajectories and the middle turns are learned after a
   prefix the model never sees at inference. `position_check()` shows it on a real row.

2. MASK BY CHARACTERS, NOT TOKENS (ported from the old Day 21 lab, finding F-01). Render the row to
   text, find the character span of the decision, then keep the tokens whose offsets fall inside it.
   Diffing token lists breaks because `\\n` + `\\n` can merge into one different token.

3. TOOL RESULTS ARE NEVER SUPERVISED. They are what the world said, not what the model should say.
   Put loss on them and you teach the model to write observations itself (hallucinated tool output).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import prompts

ROOT = Path(__file__).resolve().parents[1]
IGNORE = -100
MASK_MODES = ("decision", "all-assistant", "everything")


# ----------------------------------------------------------------------------- loading
def load_tasks(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "data" / "tasks.jsonl"
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def load_pool(path: Path | None = None, keep_failed: bool = False) -> tuple[list[dict], dict]:
    """The N19 hand-off pool, filtered and deduplicated. Returns (kept, report).

    Your own N19 file works if every line has: task_id, contract ("tool"|"sql"), user, messages,
    verdict.ok. `messages` holds the episode AFTER the user turn (assistant / tool messages).
    """
    path = path or ROOT / "data" / "trajectories.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    report = {"read": len(rows)}
    if not keep_failed:
        rows = [r for r in rows if r["verdict"]["ok"]]
    report["after_verdict_filter"] = len(rows)
    seen, out = set(), []
    for r in rows:
        key = hashlib.sha1((r["task_id"] + json.dumps(r["messages"], ensure_ascii=False, sort_keys=True))
                           .encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    report["after_dedupe"] = len(out)
    return out, report


def split_ids(tasks: list[dict]) -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    for t in tasks:
        ids[t["split"]].add(t["task_id"])
    return ids


def assert_no_leak(rows: list[dict], tasks: list[dict]) -> None:
    """Every training row must come from a TRAIN task. One leaked task inflates dev for all its rows."""
    ids = split_ids(tasks)
    leaked = {r["task_id"] for r in rows} - ids["train"]
    if leaked:
        raise AssertionError(f"{len(leaked)} task_id(s) outside the train split reached training, "
                             f"e.g. {sorted(leaked)[:3]}")


# ----------------------------------------------------------------------------- rows
def episode_messages(traj: dict, mode: str = "zero", examples: list[dict] | None = None) -> list[dict]:
    """system + user + the recorded episode. The SAME function builds evaluation prompts."""
    return ([{"role": "system", "content": prompts.system_prompt(traj["contract"], mode, examples)},
             {"role": "user", "content": traj["user"]}] + traj["messages"])


def decision_rows(traj: dict, mode: str = "zero") -> list[dict]:
    """One row per assistant decision; row i ends at decision i."""
    full = episode_messages(traj, mode)
    out = []
    for i, m in enumerate(full):
        if m["role"] == "assistant":
            out.append({"task_id": traj["task_id"], "contract": traj["contract"], "messages": full[: i + 1],
                        "step": sum(1 for x in full[: i + 1] if x["role"] == "assistant")})
    return out


# ----------------------------------------------------------------------------- render + mask
def render(tok, messages: list[dict], contract: str, add_generation_prompt: bool, tools="auto") -> str:
    """contract "tool"/"sql" = LogiX (tools from prompts.py). Free track: contract "custom" + explicit tools."""
    tools = prompts.tools_for(contract) if tools == "auto" else tools
    out = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                  add_generation_prompt=add_generation_prompt, **prompts.chat_kwargs())
    return out if isinstance(out, str) else out[0]


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]
    text: str
    offsets: list[tuple[int, int]]

    @property
    def n_supervised(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)


class TemplateNotPrefixStable(RuntimeError):
    """The prompt the model will see at inference is not a prefix of what you train on."""


def build_example(tok, row: dict, max_length: int = 2048, mask_mode: str = "decision") -> Example:
    msgs, contract = row["messages"], row["contract"]
    if msgs[-1]["role"] != "assistant":
        raise ValueError("a training row must end with the assistant decision")
    full = render(tok, msgs, contract, add_generation_prompt=False)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    spans: list[tuple[int, int]] = []
    if mask_mode == "everything":
        spans = [(0, len(full))]
    else:
        idxs = [len(msgs) - 1] if mask_mode == "decision" else [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        eos = tok.eos_token or "<|im_end|>"
        for i in idxs:
            if i == len(msgs) - 1:
                # the decision: everything the model writes after the inference prompt, up to its EOS
                prefix = render(tok, msgs[:i], contract, add_generation_prompt=True)
                if not full.startswith(prefix):
                    raise TemplateNotPrefixStable(f"row {row['task_id']} step {row.get('step')}: the "
                                                  "inference prompt is not a prefix of the training text")
                start = len(prefix)
            else:
                # an earlier turn ("all-assistant" mode): it starts where the context before it ends.
                # NOTE its prefix in this text has no empty <think> block, unlike at inference.
                start = len(render(tok, msgs[:i], contract, add_generation_prompt=False)) + len("<|im_start|>assistant\n")
            end = full.find(eos, start)
            spans.append((start, end + len(eos) if end >= 0 else len(full)))

    labels = [IGNORE] * len(ids)
    for j, (a, b) in enumerate(offs):
        if b > a and any(a >= s and b <= e for s, e in spans):
            labels[j] = ids[j]
    if len(ids) > max_length:
        raise ValueError(f"row {row['task_id']} has {len(ids)} tokens > max_length={max_length}: raise max_length "
                         "instead of truncating (truncation would cut the decision off)")
    return Example(ids, labels, full, offs)


def supervised_text(tok, ex: Example) -> str:
    return tok.decode([t for t, l in zip(ex.input_ids, ex.labels) if l != IGNORE], skip_special_tokens=False)


def segments(ex: Example) -> list[tuple[str, bool]]:
    """Contiguous (text, supervised?) runs, in character space, for a colour print of the mask."""
    out: list[tuple[str, bool]] = []
    last = 0
    for (a, b), l in zip(ex.offsets, ex.labels):
        if a > last:
            out.append((ex.text[last:a], False))
        piece, sup = ex.text[a:b], l != IGNORE
        if out and out[-1][1] == sup:
            out[-1] = (out[-1][0] + piece, sup)
        else:
            out.append((piece, sup))
        last = max(last, b)
    if last < len(ex.text):
        out.append((ex.text[last:], False))
    return out


# ----------------------------------------------------------------------------- checks
def prompt_alignment(tok, row: dict) -> dict:
    """Is the prompt evaluation will send a text prefix of the row we train on? (old lab F-31)."""
    msgs = row["messages"]
    train_text = render(tok, msgs, row["contract"], add_generation_prompt=False)
    eval_text = render(tok, msgs[:-1], row["contract"], add_generation_prompt=True)
    return {"ok": train_text.startswith(eval_text), "eval_prompt_chars": len(eval_text),
            "supervised_tail": train_text[len(eval_text):] if train_text.startswith(eval_text) else None}


def position_check(tok, traj: dict) -> list[dict]:
    """Render a WHOLE trajectory once and ask, for every assistant turn: is what precedes it in the
    training text the same as the prompt the model gets at inference for that step?"""
    msgs = episode_messages(traj)
    full = render(tok, msgs, traj["contract"], add_generation_prompt=False)
    out = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = render(tok, msgs[:i], traj["contract"], add_generation_prompt=True)
        out.append({"turn": i, "is_last": i == len(msgs) - 1, "inference_prompt_is_prefix": full.startswith(prompt),
                    "prompt_tail": prompt[-40:]})
    return out


def token_stats(lengths: list[int]) -> dict:
    import math
    s = sorted(lengths)

    def pct(p):
        return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]
    return {"n": len(s), "p50": pct(.5), "p95": pct(.95), "max": s[-1]}
