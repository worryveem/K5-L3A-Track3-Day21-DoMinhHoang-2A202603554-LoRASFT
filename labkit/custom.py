"""Free track ("đường tự do"): your own dataset and/or your own benchmark, same honest measurement.

The LogiX path (contracts "tool" / "sql") stays the default. Everything here is for groups that bring
something else: N19 trajectories of their own environment, an N20 harness, a public dataset they
researched, or a small set they wrote. The lecture's rules do not change:

  * loss only on what the model should write  → `build_example` reuses the LogiX masking idea
  * the strongest prompting baseline first     → base is run zero-shot AND few-shot (examples from TRAIN)
  * same items, same k, both sides             → `evaluate` scores base and adapted on one item list
  * held-out means held-out                    → `overlap` flags bench items that also sit in train

DATASET  (JSONL, one training example per line; any of these shapes)
  {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": ...}, ...], "tools": [...]?}
  {"prompt": "...", "completion": "..."}                       (+ optional "system")
  {"instruction": "...", "input": "...", "output": "..."}      (Alpaca)
  optional on any line: "id", "group" (lines with the same group never sit on both sides of a split)
  or  hf:<dataset>[:<split>]  (needs `pip install datasets`; columns must be one of the shapes above)

BENCHMARK  (JSONL, one item per line)
  {"id": "...", "messages": [...] | "prompt": "...", "reference": <anything>, "scorer": "exact"?,
   "tools": [...]?, "group": "..."?}
  scorers: exact · contains · regex · number · choice · json · tool_call · chrf   (see SCORERS)
  or a Python file  my_bench.py  with
      load() -> list[dict]                               (required)
      score(item, reply) -> bool | float                 (optional; else the item's "scorer")
      episode(chat, item) -> bool | float                (optional: multi-turn / agent benchmarks;
                                                          chat(messages, tools=None) -> Reply)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .data import IGNORE, ROOT, Example, render

ROLES = {"system", "user", "assistant", "tool"}


# ============================================================================ loading
def _read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    out = []
    for i, line in enumerate(open(path, encoding="utf-8"), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path.name}:{i}: không phải JSON hợp lệ ({e.msg})")
    return out


def _read_hf(spec: str) -> list[dict]:
    try:
        import datasets
    except ImportError:
        raise SystemExit("hf:… cần `pip install datasets`")
    name, _, split = spec[3:].partition(":")
    return [dict(r) for r in datasets.load_dataset(name, split=split or "train")]


def to_messages(rec: dict) -> dict:
    """One record of any supported shape → {"messages", "tools", "id", "group"}."""
    if "messages" in rec:
        msgs = rec["messages"]
    elif "prompt" in rec and ("completion" in rec or "reference" in rec):
        msgs = [{"role": "user", "content": rec["prompt"]}]
        if "completion" in rec:
            msgs.append({"role": "assistant", "content": rec["completion"]})
    elif "instruction" in rec and "output" in rec:
        user = rec["instruction"] + (f"\n\n{rec['input']}" if rec.get("input") else "")
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": rec["output"]}]
    elif "prompt" in rec:
        msgs = [{"role": "user", "content": rec["prompt"]}]
    else:
        raise ValueError(f"không nhận ra dạng record: các key {sorted(rec)[:6]} "
                         "(cần messages | prompt+completion | instruction+output)")
    if rec.get("system") and (not msgs or msgs[0]["role"] != "system"):
        msgs = [{"role": "system", "content": rec["system"]}] + msgs
    for m in msgs:
        if m.get("role") not in ROLES:
            raise ValueError(f"role lạ: {m.get('role')!r}")
    rid = str(rec.get("id") or hashlib.sha1(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10])
    return {"messages": msgs, "tools": rec.get("tools"), "id": rid, "group": str(rec.get("group") or rid)}


def load_dataset(spec: str) -> list[dict]:
    recs = _read_hf(spec) if spec.startswith("hf:") else _read_jsonl(spec)
    rows = []
    for i, r in enumerate(recs):
        try:
            row = to_messages(r)
        except ValueError as e:
            raise SystemExit(f"{spec} dòng {i + 1}: {e}")
        if not any(m["role"] == "assistant" for m in row["messages"]):
            raise SystemExit(f"{spec} dòng {i + 1}: không có lượt assistant nào để học")
        rows.append(row)
    return rows


class Bench:
    """A benchmark: items + how to score them. Built from a JSONL file or a Python module."""

    def __init__(self, spec: str, default_scorer: str = "exact", threshold: float | None = None):
        self.spec, self.name = spec, Path(spec).stem
        self.module = None
        if spec.endswith(".py"):
            p = Path(spec) if Path(spec).is_absolute() else ROOT / spec
            ms = importlib.util.spec_from_file_location(f"bench_{self.name}", p)
            self.module = importlib.util.module_from_spec(ms)
            ms.loader.exec_module(self.module)
            raw = self.module.load()
        elif spec.startswith("hf:"):
            raw = _read_hf(spec)
        else:
            raw = _read_jsonl(spec)
        self.items = []
        for i, r in enumerate(raw):
            it = to_messages(r) if ("messages" in r or "prompt" in r or "instruction" in r) else {"messages": [], "id": str(i)}
            msgs = it["messages"]
            if msgs and msgs[-1]["role"] == "assistant" and "reference" not in r:
                # a dataset-shaped line: the last assistant turn is the reference answer
                r = dict(r, reference=msgs[-1]["content"])
                msgs = msgs[:-1]
            item = dict(r)
            item.update(id=str(r.get("id", it["id"])), group=str(r.get("group", it.get("group", i))),
                        messages=msgs, tools=r.get("tools"), scorer=r.get("scorer", default_scorer))
            self.items.append(item)
        ids = [it["id"] for it in self.items]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{spec}: id bị trùng ({len(ids) - len(set(ids))} lần): mỗi item cần id riêng")
        self.threshold = threshold

    def score(self, item: dict, reply) -> float:
        if self.module is not None and hasattr(self.module, "score"):
            return float(self.module.score(item, reply))
        return float(SCORERS[item["scorer"]](reply, item.get("reference")))

    def passed(self, item: dict, s: float) -> bool:
        th = self.threshold if self.threshold is not None else (0.5 if item.get("scorer") == "chrf" else 1.0)
        return s >= th - 1e-9


# ============================================================================ scorers
def norm(s) -> str:
    s = unicodedata.normalize("NFC", str(s)).casefold().strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .。!?;:\"'`")


def _alts(ref) -> list:
    return ref if isinstance(ref, list) else [ref]


def _text(reply) -> str:
    return reply if isinstance(reply, str) else reply.text


def s_exact(reply, ref):
    return float(norm(_text(reply)) in {norm(r) for r in _alts(ref)})


def s_contains(reply, ref):
    t = norm(_text(reply))
    return float(any(norm(r) in t for r in _alts(ref)))


def s_regex(reply, ref):
    return float(any(re.search(r, _text(reply), re.S | re.I) for r in _alts(ref)))


NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def s_number(reply, ref):
    """The LAST number in the answer equals the reference (1e-6 relative). '1,234.5' and '1.234,5' handled."""
    nums = NUM.findall(_text(reply))
    if not nums:
        return 0.0
    raw = nums[-1]
    val = raw.replace(",", "") if raw.count(",") and raw.count(".") <= 1 and raw.rfind(",") < raw.rfind(".") \
        else raw.replace(".", "").replace(",", ".") if raw.count(",") == 1 and len(raw.split(",")[1]) != 3 else raw.replace(",", "")
    try:
        got = float(val)
    except ValueError:
        return 0.0
    return float(any(math.isclose(got, float(r), rel_tol=1e-6, abs_tol=1e-9) for r in _alts(ref)))


def s_choice(reply, ref):
    m = re.search(r"\b([A-J])\b", _text(reply).strip().upper())
    return float(bool(m) and m.group(1) in {str(r).strip().upper()[:1] for r in _alts(ref)})


def first_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    cand = m.group(1) if m else text
    start = min([i for i in (cand.find("{"), cand.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(cand[start:])[0]
    except ValueError:
        return None


def _subset(ref, got) -> bool:
    if isinstance(ref, dict):
        return isinstance(got, dict) and all(k in got and _subset(v, got[k]) for k, v in ref.items())
    if isinstance(ref, list):
        return isinstance(got, list) and len(ref) == len(got) and all(_subset(a, b) for a, b in zip(ref, got))
    if isinstance(ref, str) and isinstance(got, str):
        return norm(ref) == norm(got)
    if isinstance(ref, (int, float)) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return math.isclose(ref, got, rel_tol=1e-6, abs_tol=1e-9)
    return ref == got


def s_json(reply, ref):
    """Every key of the reference must be present with the same value (extra keys allowed)."""
    got = first_json(_text(reply))
    refs = [first_json(r) if isinstance(r, str) else r for r in _alts(ref)]   # a JSON string reference is parsed
    return float(got is not None and any(r is not None and _subset(r, got) for r in refs))


def s_tool_call(reply, ref):
    """First tool call: same name, and the reference arguments are a subset of the model's."""
    calls = [] if isinstance(reply, str) else reply.tool_calls
    if not calls:
        return 0.0
    return float(any(calls[0]["name"] == r["name"] and _subset(r.get("arguments", {}), calls[0]["arguments"])
                     for r in _alts(ref)))


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF (Popović 2015): character n-gram F-score, n = 1..6, β = 2. Spaces removed."""
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    ps, rs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        ps.append(m / sum(hc.values()))
        rs.append(m / sum(rc.values()))
    if not ps:
        return 0.0
    p, rr = sum(ps) / len(ps), sum(rs) / len(rs)
    return 0.0 if p + rr == 0 else (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


def s_chrf(reply, ref):
    return max(chrf(_text(reply), str(r)) for r in _alts(ref))


SCORERS = {"exact": s_exact, "contains": s_contains, "regex": s_regex, "number": s_number,
           "choice": s_choice, "json": s_json, "tool_call": s_tool_call, "chrf": s_chrf}


# ============================================================================ split + overlap
def split(rows: list[dict], dev_share: float, seed: int = 21) -> tuple[list[dict], list[dict]]:
    """Split by GROUP: all lines of one group land on the same side."""
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    n_dev = max(1, round(len(groups) * dev_share))
    dev_g = set(groups[:n_dev])
    return [r for r in rows if r["group"] not in dev_g], [r for r in rows if r["group"] in dev_g]


def _user_text(msgs: list[dict]) -> str:
    return "\n".join(str(m.get("content") or "") for m in msgs if m["role"] == "user")


def _shingles(t: str, n: int = 8) -> set:
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))} if w else set()


def overlap(train: list[dict], items: list[dict], n: int = 8, near: float = 0.6) -> dict:
    """Held-out check. exact = same user text after normalising; near = ≥ `near` of the item's word
    8-grams also occur in ONE training example; group = same group id on both sides."""
    exact_idx = {norm(_user_text(r["messages"])) for r in train}
    groups = {r["group"] for r in train}
    index = defaultdict(set)
    for i, r in enumerate(train):
        for s in _shingles(_user_text(r["messages"]), n):
            index[s].add(i)
    exact, nearl, grp = [], [], []
    for it in items:
        ut = _user_text(it["messages"])
        if norm(ut) in exact_idx:
            exact.append(it["id"])
            continue
        sh = _shingles(ut, n)
        hits = Counter(j for s in sh for j in index.get(s, ()))
        if sh and hits and max(hits.values()) / len(sh) >= near:
            nearl.append(it["id"])
        if it.get("group") in groups and not it["group"].isdigit():
            grp.append(it["id"])
    return {"items": len(items), "exact": len(exact), "near": len(nearl), "same_group": len(grp),
            "examples": (exact + nearl + grp)[:5]}


# ============================================================================ rows + mask
def rows_for_training(ds: list[dict], mask: str = "last") -> list[dict]:
    """mask "last": one row per assistant turn, supervise only that turn (= LogiX "decision").
    mask "all-assistant": one row per example, every assistant turn supervised."""
    out = []
    for ex in ds:
        msgs = ex["messages"]
        if mask == "all-assistant":
            last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            out.append({**ex, "messages": msgs[: last + 1], "mask": "all-assistant"})
            continue
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                out.append({**ex, "messages": msgs[: i + 1], "mask": "last"})
    return out


def build_example(tok, row: dict, max_length: int = 2048) -> Example:
    """Same rule as labkit.data.build_example, any chat model: render, find the character span(s) the
    model must write, keep only tokens inside them. Refuses rows whose inference prompt is not a prefix."""
    msgs, tools = row["messages"], row.get("tools")
    full = render(tok, msgs, "custom", add_generation_prompt=False, tools=tools)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    idxs = [len(msgs) - 1] if row.get("mask", "last") == "last" else [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    spans = []
    for i in idxs:
        prefix = render(tok, msgs[:i], "custom", add_generation_prompt=True, tools=tools)
        if i == len(msgs) - 1 and not full.startswith(prefix):
            from .data import TemplateNotPrefixStable
            raise TemplateNotPrefixStable(f"row {row['id']}: the inference prompt is not a prefix of the training text "
                                          "(the chat template renders the last turn differently); use --mask last")
        nxt = render(tok, msgs[: i + 1], "custom", add_generation_prompt=False, tools=tools)
        if full.startswith(prefix) and full.startswith(nxt):
            # the normal case: from the end of the inference prompt to the end-of-turn marker (not the newline after)
            start, end = len(prefix), len(nxt.rstrip())
        else:
            # an earlier turn the template renders differently from inference (e.g. Qwen3 drops the empty think
            # block on non-final turns): supervise its content + the end-of-turn marker that follows it
            content = str(msgs[i].get("content") or "")
            base = len(render(tok, msgs[:i], "custom", add_generation_prompt=False, tools=tools))
            start = full.find(content, base) if content else -1
            if start < 0:
                raise ValueError(f"row {row['id']}: cannot locate assistant turn {i} in the rendered text; use --mask last")
            c_end = start + len(content)
            marker = nxt[nxt.rfind(content) + len(content):].rstrip() if content in nxt else ""
            end = c_end + len(marker) if marker and full.startswith(marker, c_end) else c_end
        spans.append((start, end))
    labels = [IGNORE] * len(ids)
    for j, (a, b) in enumerate(offs):
        if b > a and any(a >= s and b <= e for s, e in spans):
            labels[j] = ids[j]
    if len(ids) > max_length:
        raise ValueError(f"row {row['id']} has {len(ids)} tokens > max_length={max_length}: raise --max-length "
                         "or drop long rows (truncating would cut the answer off)")
    if not any(l != IGNORE for l in labels):
        raise ValueError(f"row {row['id']}: no supervised token (empty assistant turn?)")
    return Example(ids, labels, full, offs)


# ============================================================================ evaluation
def few_shot_messages(train: list[dict], k: int, seed: int = 0) -> list[dict]:
    """K training examples as REAL chat turns (user/assistant pairs) placed before the item."""
    pool = [r for r in train if r["messages"] and r["messages"][-1]["role"] == "assistant"
            and not any(m["role"] == "tool" for m in r["messages"])]
    shots = random.Random(seed).sample(pool, min(k, len(pool)))
    out = []
    for r in shots:
        out += [m for m in r["messages"] if m["role"] in ("user", "assistant")][-2:]
    return out


def _with_shots(msgs: list[dict], shots: list[dict]) -> list[dict]:
    if not shots:
        return msgs
    head = [m for m in msgs[:1] if m["role"] == "system"]
    return head + shots + msgs[len(head):]


def evaluate(backend, bench: Bench, items: list[dict], mode: str = "zero", shots: list[dict] | None = None,
             k: int = 3, temperature: float = 0.7, batch_size: int = 16, max_new_tokens: int = 256,
             label: str = "live", progress: bool = True) -> dict:
    """Same output shape as labkit.evaluate.run, so tables, verify.py and step 4 read it unchanged."""
    shots = shots if mode == "few" else []
    t0 = time.time()
    trials = []
    episode = getattr(bench.module, "episode", None) if bench.module else None
    if episode:
        for it in items:
            for trial in range(k):
                used = {"p": 0, "c": 0}

                def chat(messages, tools=None, _s=1000 * trial):
                    r = backend.chat([_with_shots(messages, shots)], "custom", temperature=temperature,
                                     max_new_tokens=max_new_tokens, seed=_s + len(messages), tools=tools)[0]
                    used["p"] += r.prompt_tokens
                    used["c"] += r.completion_tokens
                    return r
                s = float(episode(chat, it))
                trials.append({"task_id": it["id"], "trial": trial, "score": round(s, 4), "ok": bench.passed(it, s),
                               "prompt_tokens": used["p"], "completion_tokens": used["c"], "answer": ""})
    else:
        jobs = [(it, trial) for it in items for trial in range(k)]
        by_tools = defaultdict(list)
        for j in jobs:
            by_tools[json.dumps(j[0].get("tools"), sort_keys=True)].append(j)
        done = 0
        for key, group in by_tools.items():
            tools = json.loads(key)
            for i in range(0, len(group), batch_size):
                chunk = group[i:i + batch_size]
                replies = backend.chat([_with_shots(it["messages"], shots) for it, _ in chunk], "custom",
                                       temperature=temperature, max_new_tokens=max_new_tokens,
                                       seed=1000 * chunk[0][1] + i, tools=tools)
                for (it, trial), r in zip(chunk, replies):
                    s = bench.score(it, r)
                    trials.append({"task_id": it["id"], "trial": trial, "score": round(s, 4), "ok": bench.passed(it, s),
                                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                                   "answer": (r.text or json.dumps(r.tool_calls, ensure_ascii=False))[:400]})
                done += len(chunk)
                if progress:
                    print(f"  [{bench.name}/{mode}] {done}/{len(jobs)} · {time.time() - t0:.0f}s", flush=True)
    per = defaultdict(list)
    for t in trials:
        per[t["task_id"]].append(t["ok"])
    solved = sum(t["ok"] for t in trials)
    toks = sum(t["prompt_tokens"] + t["completion_tokens"] for t in trials)
    return {
        "contract": "custom", "bench": bench.spec, "mode": mode, "model": backend.label, "backend": backend.name,
        "label": label, "k": k, "temperature": temperature, "n_tasks": len(items),
        "task_ids": sorted(per), "pass1": round(solved / max(1, len(trials)), 4),
        "pass_k": round(sum(all(v) for v in per.values()) / max(1, len(per)), 4),
        "mean_score": round(sum(t["score"] for t in trials) / max(1, len(trials)), 4),
        "format": None,
        "prompt_tokens_per_call": round(sum(t["prompt_tokens"] for t in trials) / max(1, len(trials))),
        "tokens_per_solved": round(toks / solved) if solved else None,
        "wall_s": round(time.time() - t0, 1), "per_task": {t: sum(v) for t, v in per.items()},
        "n_shots": len(shots) // 2, "trials": trials,
    }
