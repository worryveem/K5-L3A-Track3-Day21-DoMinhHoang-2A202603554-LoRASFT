"""Step 3 on the free track (called by 3_compare.py --bench): base (best prompt) vs adapted on YOUR benchmark.

Runs, all on the same item IDs, same k, same sampling:
  base · zero        your items as they are
  base · few         + K training examples as real chat turns (the strongest cheap prompt baseline)
  adapted · zero     your adapter, no examples (they are in the weights now)
  regression         something you did NOT train on, base vs adapted (default: LogiX SQL dev, few-shot)
Writes results/base-custom-*.json, results/adapted-custom-zero.json, results/compare.json, results/summary.md.
"""
import gc
import json
from pathlib import Path

from _common import ROOT, banner

from labkit import custom, data, evaluate
from labkit.generate import HFBackend


def _free(obj):
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run(a):
    bench = custom.Bench(a.bench, default_scorer=a.scorer, threshold=a.threshold)
    items = bench.items[: a.limit] if a.limit else bench.items
    train_spec = a.data or ("data/custom/train.jsonl" if (ROOT / "data/custom/train.jsonl").exists() else None)
    train = custom.load_dataset(train_spec) if train_spec else []
    shots = custom.few_shot_messages(train, a.shots) if train and a.shots else []
    ov = custom.overlap(train, items) if train else None
    if ov and (ov["exact"] or ov["near"]):
        print(f"⚠ {ov['exact']} item trùng hẳn, {ov['near']} item gần trùng với dữ liệu train: điểm adapted sẽ bị thổi phồng. "
              "Ghi rõ trong REPORT hoặc loại chúng ra.")
    reg = None if a.regress == "none" else a.regress
    reg_items = None
    if reg and reg != "logix-sql":
        reg_bench = custom.Bench(reg, default_scorer=a.scorer)
        reg_items = reg_bench.items[: a.limit] if a.limit else reg_bench.items
    sql_dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == "sql"]
    sql_dev = sql_dev[: a.limit] if a.limit else sql_dev

    def one(backend, who, label):
        out = []
        modes = ["zero", "few"] if who == "base" and shots else ["zero"]
        for mode in modes:
            banner(f"{who} · {bench.name} · {mode}")
            r = custom.evaluate(backend, bench, items, mode=mode, shots=shots, k=a.k, temperature=a.temperature,
                                batch_size=a.batch, max_new_tokens=a.max_new, label=label)
            r["name"] = f"{who}-custom-{mode}"
            out.append(r)
        if reg == "logix-sql":
            banner(f"{who} · regression · LogiX SQL · few")
            r = evaluate.run(backend, sql_dev, "sql", mode="few", k=a.k, temperature=a.temperature,
                             batch_size=a.batch, label=label)
            r["name"] = f"{who}-sql-few"
            out.append(r)
        elif reg:
            banner(f"{who} · regression · {Path(reg).stem} · zero")
            r = custom.evaluate(backend, reg_bench, reg_items, mode="zero", k=a.k, temperature=a.temperature,
                                batch_size=a.batch, max_new_tokens=a.max_new, label=label)
            r["name"] = f"{who}-regress-zero"
            out.append(r)
        for r in out:
            evaluate.save(r, r["name"])
        return out

    base = HFBackend(model_id=a.model)
    results = one(base, "base", "live")
    del base
    _free(None)
    adapted = HFBackend(model_id=a.model, adapter=str(ROOT / a.adapter))
    res_ad = one(adapted, "adapted", a.label)
    for r in res_ad:
        r.update(adapter=a.adapter, adapter_origin="instructor" if a.label == "recorded" else "student", evaluation="live")
        evaluate.save(r, r["name"])
    results += res_ad

    best = max((r for r in results if r["name"].startswith("base-custom")), key=lambda r: (r["pass_k"], r["mean_score"]))
    ad = next(r for r in results if r["name"] == "adapted-custom-zero")
    assert ad["task_ids"] == best["task_ids"], "base and adapted must be scored on the same item IDs"
    rb = next((r for r in results if r["name"] in ("base-sql-few", "base-regress-zero")), None)
    ra = next((r for r in results if r["name"] in ("adapted-sql-few", "adapted-regress-zero")), None)
    verdict = {
        "track": "free", "trained_contract": "custom", "bench": a.bench, "data": train_spec, "model": a.model,
        "best_base_prompt": best["mode"], "k": a.k, "n_items": len(items), "shots": len(shots) // 2,
        "pass_k": {"base_best": best["pass_k"], "adapted": ad["pass_k"]},
        "mean_score": {"base_best": best["mean_score"], "adapted": ad["mean_score"]},
        "tokens_per_solved": {"base_best": best["tokens_per_solved"], "adapted": ad["tokens_per_solved"]},
        "regression": ({"contract": "sql" if reg == "logix-sql" else Path(reg).stem, "base": rb["pass_k"],
                        "adapted": ra["pass_k"], "delta": round(ra["pass_k"] - rb["pass_k"], 4)} if rb and ra
                       else {"contract": None, "base": None, "adapted": None, "delta": None}),
        "overlap": ov,
    }
    (ROOT / "results" / "compare.json").write_text(json.dumps(verdict, indent=1, ensure_ascii=False), encoding="utf-8")
    md = "# Kết quả bước 3 · đường tự do\n\n" + evaluate.table(results) + "\n\n```json\n" + json.dumps(verdict, indent=1, ensure_ascii=False) + "\n```\n"
    (ROOT / "results" / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + evaluate.table(results))
    print(json.dumps(verdict, indent=1, ensure_ascii=False))
