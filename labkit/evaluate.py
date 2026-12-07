"""Run a model on the dev tasks of one contract and score it the way N20 does.

Per task we run k trials (sampling, temperature > 0) and the checker gives each trial PASS/FAIL.
  pass^1  mean success over all trials
  pass^k  share of tasks where ALL k trials pass (τ-bench, arXiv:2406.12045): reliability, not luck
  tokens / solved   all tokens spent (prompt + completion, failed trials included) / number of PASS trials
  format            tool: share of turns that are a well-formed tool call or a plain answer
                    sql:  share of answers holding exactly one ```sql``` block that SQLite can EXPLAIN

The tool contract is graded end to end: the model's tool calls really run against a private copy of the
LogiX database, and the end-state checker reads the database afterwards.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from logix.tasks import build_db, check_sql, check_tool_episode, extract_sql
from logix.world import TOOL_NAMES, call_tool, clone

from . import prompts
from .data import ROOT, load_pool

MAX_STEPS = 6


def few_shot_examples(contract: str, mode: str) -> list[dict] | None:
    if mode == "zero":
        return None
    from .data import load_tasks
    pool, _ = load_pool()
    train_ids = {t["task_id"] for t in load_tasks() if t["split"] == "train"}
    # demonstrations come from TRAIN tasks only, checked here (not assumed): a custom N19 pool could
    # otherwise put a dev task's own answer into the prompt
    cands = [p for p in pool if p["source"] == "expert" and p["task_id"] in train_ids]
    k = prompts.FEW_K if mode == "few" else 3 * prompts.FEW_K
    return prompts.pick_examples(cands, contract, k)


def _episode_start(task, mode, examples):
    return [{"role": "system", "content": prompts.system_prompt(task["contract"], mode, examples)},
            {"role": "user", "content": task["user"]}]


def run(backend, tasks: list[dict], contract: str, mode: str = "zero", k: int = 3, temperature: float = 0.7,
        batch_size: int = 16, label: str = "live", progress: bool = True) -> dict:
    tasks = [t for t in tasks if t["contract"] == contract]
    world = build_db()
    examples = few_shot_examples(contract, mode)
    eps = []
    for t in tasks:
        for trial in range(k):
            eps.append({"task": t, "trial": trial, "msgs": _episode_start(t, mode, examples),
                        "db": clone(world) if contract == "tool" else None, "done": False, "turns": 0,
                        "ptok": 0, "ctok": 0, "fmt_ok": 0, "fmt_n": 0, "answer": ""})
    t0 = time.time()
    step = 0
    while True:
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        step += 1
        for i in range(0, len(active), batch_size):
            chunk = active[i:i + batch_size]
            replies = backend.chat([e["msgs"] for e in chunk], contract, temperature=temperature,
                                   seed=1000 * step + i)
            for e, r in zip(chunk, replies):
                e["ptok"] += r.prompt_tokens
                e["ctok"] += r.completion_tokens
                e["turns"] += 1
                e["fmt_n"] += 1
                if contract == "sql":
                    e["answer"] = r.text
                    e["fmt_ok"] += _sql_wellformed(r.text)
                    e["done"] = True
                    continue
                good = not r.malformed and all(c["name"] in TOOL_NAMES and isinstance(c["arguments"], dict)
                                               for c in r.tool_calls)
                e["fmt_ok"] += good
                if r.tool_calls and good:
                    e["msgs"].append({"role": "assistant", "content": r.text, "tool_calls": [
                        {"type": "function", "function": c} for c in r.tool_calls]})
                    for c in r.tool_calls:
                        e["msgs"].append({"role": "tool", "name": c["name"],
                                          "content": call_tool(e["db"], c["name"], c["arguments"])})
                    if e["turns"] >= MAX_STEPS:
                        e["done"] = True
                else:
                    e["msgs"].append({"role": "assistant", "content": r.text})
                    e["done"] = True
        if progress:
            n_done = sum(e["done"] for e in eps)
            print(f"  [{contract}/{mode}] round {step}: {n_done}/{len(eps)} episodes done · "
                  f"{time.time() - t0:.0f}s", flush=True)

    per_task: dict[str, list[bool]] = {}
    for e in eps:
        if contract == "tool":
            v = check_tool_episode(world, e["task"], e["msgs"][2:], e["db"])
        else:
            v = check_sql(world, e["task"], e["answer"])
        e["verdict"] = v.as_dict()
        per_task.setdefault(e["task"]["task_id"], []).append(v.ok)

    n_trials = len(eps)
    solved = sum(e["verdict"]["ok"] for e in eps)
    tokens = sum(e["ptok"] + e["ctok"] for e in eps)
    res = {
        "contract": contract, "mode": mode, "model": backend.label, "backend": backend.name, "label": label,
        "k": k, "temperature": temperature, "n_tasks": len(tasks), "task_ids": sorted(per_task),
        "pass1": round(solved / n_trials, 4),
        "pass_k": round(sum(all(v) for v in per_task.values()) / len(per_task), 4),
        "format": round(sum(e["fmt_ok"] for e in eps) / max(1, sum(e["fmt_n"] for e in eps)), 4),
        "prompt_tokens_per_call": round(sum(e["ptok"] for e in eps) / max(1, sum(e["turns"] for e in eps))),
        "tokens_per_solved": round(tokens / solved) if solved else None,
        "wall_s": round(time.time() - t0, 1),
        "per_task": {tid: sum(v) for tid, v in per_task.items()},
        "failures": _top_failures(eps),
        "demo_task_ids": [e.get("task_id") for e in (examples or [])],
        # one record per trial, so anyone can recompute pass^k / tokens per solved from the JSON
        "trials": [{"task_id": e["task"]["task_id"], "trial": e["trial"], "turns": e["turns"],
                    "prompt_tokens": e["ptok"], "completion_tokens": e["ctok"], "ok": e["verdict"]["ok"],
                    "reason": e["verdict"]["reason"]} for e in eps],
        "samples": [{"task_id": e["task"]["task_id"], "user": e["task"]["user"], "verdict": e["verdict"],
                     "episode": e["msgs"][2:] if contract == "tool" else e["answer"]} for e in eps[: 3 * k: k]],
    }
    return res


def _sql_wellformed(text: str) -> bool:
    """Same extraction as the checker (exactly one ```sql``` block), plus: SQLite can parse it."""
    sql = extract_sql(text or "")
    if not sql:
        return False
    try:
        sqlite3.connect(":memory:").execute("EXPLAIN " + sql)
    except sqlite3.Error as e:
        return "no such table" in str(e) or "no such column" in str(e)   # parses; schema is checked later
    return True


def _top_failures(eps, n=6):
    from collections import Counter
    c = Counter(e["verdict"]["reason"] for e in eps if not e["verdict"]["ok"])
    return c.most_common(n)


def save(res: dict, name: str) -> Path:
    out = ROOT / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def table(rows: list[dict]) -> str:
    head = "| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |\n|---|---|---|---|---|---|---|---|---|"
    lines = [head]
    for r in rows:
        lines.append(f"| {r.get('name', r['model'])} | {r['contract']} | {r['mode']} | {r['pass1']:.2f} | "
                     f"{r['pass_k']:.2f} | {'—' if r.get('format') is None else format(r['format'], '.2f')} | {r['prompt_tokens_per_call']} | "
                     f"{r['tokens_per_solved'] or '—'} | {r['label']} |")
    return "\n".join(lines)
