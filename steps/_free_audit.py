"""Step 1 on the free track: check YOUR data and benchmark before training (called by 1_mask_audit.py --data).

Prints one row with its mask, counts what the loss sees, and checks that the benchmark is really held out.
Writes submission/mask_audit.md (same deliverable as the LogiX path) and results/free_check.json.
"""
import json

from _common import BOLD, END, GREEN, GREY, ROOT, banner

from labkit import custom, data


def run(a, tok):
    ds = custom.load_dataset(a.data)
    made = None
    if a.split:
        train, dev = custom.split(ds, a.split)
        out = ROOT / "data" / "custom"
        out.mkdir(parents=True, exist_ok=True)
        for name, part in (("train", train), ("dev", dev)):
            with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in part:
                    rec = {"id": r["id"], "group": r["group"], "messages": r["messages"]}
                    if r.get("tools"):
                        rec["tools"] = r["tools"]
                    if name == "dev":
                        rec["scorer"] = a.scorer
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        made = {"train": len(train), "dev": len(dev), "dir": "data/custom", "by": "group"}
        print(f"đã tách theo group → data/custom/train.jsonl ({len(train)}) · data/custom/dev.jsonl ({len(dev)}, "
              f"scorer={a.scorer})")
        ds, a.bench = train, a.bench or "data/custom/dev.jsonl"

    rows = custom.rows_for_training(ds, a.mask)
    lens, sup, skipped = [], [], []
    for r in rows:
        try:
            ex = custom.build_example(tok, r, max_length=10 ** 6)
            lens.append(len(ex.input_ids))
            sup.append(ex.n_supervised)
        except ValueError as e:
            skipped.append(str(e))
    if not lens:
        raise SystemExit("không dựng được dòng nào: " + (skipped[0] if skipped else "dataset rỗng"))
    stats = data.token_stats(lens)
    share = sum(sup) / sum(lens)
    row = rows[min(a.row, len(rows) - 1)]
    ex = custom.build_example(tok, row, max_length=10 ** 6)
    segs = data.segments(ex)

    banner(f"free track · {a.data} · row {a.row} ({row['id']}) · mask = {a.mask}")
    for text, s in segs:
        show = text if s or len(text) < 500 else text[:200] + f" …[{len(text) - 400} ký tự]… " + text[-200:]
        print((GREEN if s else GREY) + show + END, end="")
    print("\n")
    sup_text = data.supervised_text(tok, ex)
    tool_bits = [str(m["content"])[:40] for m in row["messages"] if m["role"] == "tool" and m.get("content")]
    tool_sup = any(b in sup_text for b in tool_bits)

    ov, bench_info = None, None
    if a.bench:
        bench = custom.Bench(a.bench, default_scorer=a.scorer)
        ov = custom.overlap(ds, bench.items)
        scorers = sorted({it["scorer"] for it in bench.items}) if not (bench.module and hasattr(bench.module, "score")) else ["python score()"]
        bench_info = {"spec": a.bench, "items": len(bench.items), "scorers": scorers,
                      "episode": bool(bench.module and hasattr(bench.module, "episode"))}

    banner("Kiểm tra")
    checks = {
        "examples → rows": f"{len(ds)} → {len(rows)} (mask {a.mask})",
        "tokens per row (p50 / p95 / max)": f"{stats['p50']} / {stats['p95']} / {stats['max']}",
        "supervised share of all tokens": f"{share:.1%}",
        "rows skipped": len(skipped),
        "this row: supervised tokens": f"{ex.n_supervised} / {len(ex.input_ids)}",
        "tool results supervised?": tool_sup,
    }
    if bench_info:
        checks["benchmark"] = f"{bench_info['items']} items · scorer {', '.join(bench_info['scorers'])}"
        checks["overlap train ↔ bench (exact / near / same group)"] = f"{ov['exact']} / {ov['near']} / {ov['same_group']}"
    for k, v in checks.items():
        print(f"  {k}: {BOLD}{v}{END}")
    if ov and (ov["exact"] or ov["near"] or ov["same_group"]):
        print(f"\n  ⚠ {ov['exact'] + ov['near'] + ov['same_group']} item của benchmark giống dữ liệu train, ví dụ {ov['examples']}. "
              "Bỏ chúng khỏi train (hoặc khỏi bench) rồi chạy lại, hoặc giải thích trong REPORT.")
    if stats["max"] > a.max_length:
        print(f"\n  ⚠ có dòng dài {stats['max']} token > --max-length {a.max_length}: bước 2 sẽ bỏ qua chúng.")

    res = {"track": "free", "data": a.data, "split": made, "mask": a.mask, "examples": len(ds), "rows": len(rows),
           "tokens": stats, "supervised_share": round(share, 4), "skipped": len(skipped), "bench": bench_info,
           "overlap": ov, "row_shown": row["id"], "supervised_text": sup_text}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "free_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ROOT / "submission" / "mask_audit.md"
    md.parent.mkdir(exist_ok=True)
    if not md.exists() or "<!-- auto -->" in md.read_text(encoding="utf-8"):
        ctx = "".join(t for t, s in segs if not s)
        md.write_text(f"""<!-- auto --> (bước 1 tự sinh file này; viết phần nhận xét của bạn ở cuối rồi xoá dòng auto)
# Mask audit · đường tự do · {a.data} · row {row['id']}

## Phần được tính loss ({ex.n_supervised} / {len(ex.input_ids)} token)

```text
{sup_text}
```

## Phần chỉ là context (trích)

```text
{ctx[-600:]}
```

| Kiểm tra | Kết quả |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in checks.items()) + """

## Nhận xét của bạn

<!-- 3–5 câu: dữ liệu từ đâu, phần nào mang loss và vì sao, benchmark có thật sự held-out không (số overlap). -->
""", encoding="utf-8")
        print(f"\nđã ghi {md.relative_to(ROOT)} · thêm nhận xét của bạn vào cuối file")
