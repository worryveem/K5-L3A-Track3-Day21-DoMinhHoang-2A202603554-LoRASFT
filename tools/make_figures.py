#!/usr/bin/env python3
"""Draw the README figures (assets/*.svg) from the lab's own data. Re-run after changing data/.

Pool / row / split numbers are computed here from data/. Token counts come from results/mask_audit.json
and results/*.json when they exist, otherwise from the measurements of 2026-12-06 (Qwen3-0.6B tokenizer),
listed in MEASURED below. The results chart is drawn only when step 3 results exist.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labkit import data  # noqa: E402

A = ROOT / "assets"
A.mkdir(exist_ok=True)
MEASURED = {  # Qwen3-0.6B tokenizer, transformers 5.26.0, 2026-12-06
    "row_tokens": 1194, "decision": 37, "all_assistant": 106,
    "prompt_tool": {"zero": 911, "few": 1841}, "prompt_sql": {"zero": 254, "few": 486},   # first call, mean of 60 dev tasks
}

STYLE = """<style>
.bg{fill:#fdfcf9}.ink{fill:#16171b}.ink2{fill:#41454d}.ink3{fill:#6b707a}.line{stroke:#dad6cc}
.blue{fill:#1f57c8}.gold{fill:#c99a2e}.green{fill:#16794a}.grey{fill:#c9c5bb}.purple{fill:#6d3fd1}.red{fill:#b4232f}.teal{fill:#0f6e78}
.sblue{stroke:#1f57c8}.sgreen{stroke:#16794a}.steal{stroke:#0f6e78}.sred{stroke:#b4232f}.sink3{stroke:#6b707a}
.tint{fill:#ebe8df}.tgreen{fill:#daf0e3}.tpurple{fill:#ebe3fb}.tteal{fill:#d9eeee}.tblue{fill:#e0e8fb}.tred{fill:#f8dfe0}.tgold{fill:#f5ebcf}
text{font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.h{font-size:22px;font-weight:700}.b{font-size:16px}.s{font-size:13px}.m{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px}
.big{font-size:30px;font-weight:800}
@media (prefers-color-scheme:dark){.bg{fill:#14171d}.ink{fill:#eceef2}.ink2{fill:#b8bdc7}.ink3{fill:#969cab}.line{stroke:#2b3039}
.grey{fill:#3a3f49}.tint{fill:#1b1f27}.tgreen{fill:#12301f}.tpurple{fill:#241a3d}.tteal{fill:#122a2d}.tblue{fill:#16203d}.tred{fill:#3b1a1e}.tgold{fill:#33270c}
.blue{fill:#8aa9ff}.green{fill:#5fd38e}.purple{fill:#b49bff}.red{fill:#ff7b85}.teal{fill:#4cc3cc}.gold{fill:#f0c050}
.sblue{stroke:#8aa9ff}.sgreen{stroke:#5fd38e}.steal{stroke:#4cc3cc}.sred{stroke:#ff7b85}}
</style>"""


def svg(name, w, h, body, title):
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{title}">'
           f'<title>{title}</title>{STYLE}<rect class="bg" width="{w}" height="{h}" rx="14"/>{body}</svg>')
    (A / name).write_text(out, encoding="utf-8")
    print("wrote", A / name)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fig_path():
    steps = [("1", "Mask audit", "15′", "in token được tính loss", "tgreen", "green"),
             ("2", "Data + train", "45′", "LoRA r=16 trên 0.6B", "tgold", "gold"),
             ("3", "So sánh", "25′", "base prompt tốt nhất vs adapted", "tblue", "blue"),
             ("4", "Export", "20′", "GGUF → chạy lại dev", "tteal", "teal")]
    b, x = "", 30
    for i, (n, t, mins, sub, tint, col) in enumerate(steps):
        b += (f'<rect x="{x}" y="58" width="200" height="118" rx="12" class="{tint}"/>'
              f'<circle cx="{x + 30}" cy="90" r="18" class="{col}"/><text x="{x + 30}" y="96" text-anchor="middle" '
              f'class="b" style="fill:#fff;font-weight:700">{n}</text>'
              f'<text x="{x + 58}" y="96" class="b ink" style="font-weight:700">{t}</text>'
              f'<text x="{x + 18}" y="132" class="s ink2">{sub}</text><text x="{x + 18}" y="160" class="s ink3">{mins}</text>')
        if i < 3:
            b += f'<path d="M{x + 206} 117 l18 0" class="sink3" style="stroke-width:3"/><path d="M{x + 222} 110 l8 7 -8 7z" class="ink3"/>'
        x += 236
    b += '<text x="30" y="38" class="h ink">Một đường thẳng, bốn bước · 105 phút</text>'
    b += '<text x="30" y="206" class="s ink3">Không kịp train? Dùng adapter recorded của GV ở bước 3–4 và ghi rõ nhãn "recorded".</text>'
    svg("lab21-path.svg", 980, 224, b, "Bốn bước của LAB 21")


def fig_funnel():
    pool_all = [json.loads(line) for line in open(ROOT / "data/trajectories.jsonl", encoding="utf-8")]
    kept, rep = data.load_pool()
    rows = Counter(r["contract"] for p in kept for r in data.decision_rows(p))
    tasks = data.load_tasks()
    sp = Counter((t["contract"], t["split"]) for t in tasks)
    fails = Counter(p["verdict"]["reason"] for p in pool_all if not p["verdict"]["ok"])
    stages = [("trajectory từ N19", rep["read"], "teal"), ("checker PASS", rep["after_verdict_filter"], "green"),
              ("sau dedupe", rep["after_dedupe"], "green")]
    mx, b = rep["read"], '<text x="30" y="38" class="h ink">Từ trajectory đến dòng SFT: lọc, khử trùng, tách theo task</text>'
    for i, (lab, n, col) in enumerate(stages):
        w = 360 * n / mx
        y = 70 + i * 58
        b += (f'<rect x="30" y="{y}" width="{w:.0f}" height="40" rx="8" class="{col}" opacity=".85"/>'
              f'<text x="{40 + w:.0f}" y="{y + 26}" class="b ink"><tspan style="font-weight:700">{n:,}</tspan> {lab}</text>')
    y = 70 + 3 * 58
    b += (f'<text x="30" y="{y + 24}" class="b ink">→ <tspan style="font-weight:700">{rows["tool"]:,}</tspan> dòng tool-call + '
          f'<tspan style="font-weight:700">{rows["sql"]:,}</tspan> dòng SQL (mỗi quyết định một dòng)</text>')
    b += f'<text x="30" y="{y + 50}" class="s ink3">lý do bị loại nhiều nhất: ' + esc(" · ".join(f"{r} ({c})" for r, c in fails.most_common(2))) + "</text>"
    # split bar
    x0, yb = 640, 82
    b += f'<text x="{x0}" y="{yb - 14}" class="b ink" style="font-weight:700">Tách theo task_id, không theo dòng</text>'
    for j, c in enumerate(("tool", "sql")):
        tot = sum(sp[(c, s)] for s in ("train", "dev"))   # data/tasks.jsonl ships train + dev only
        xx = x0
        yy = yb + j * 74
        b += f'<text x="{x0}" y="{yy + 16}" class="s ink2">{c} · {tot} task</text>'
        for s, cls in (("train", "teal"), ("dev", "blue")):
            w = 300 * sp[(c, s)] / tot
            b += f'<rect x="{xx:.0f}" y="{yy + 24}" width="{w - 3:.0f}" height="26" rx="6" class="{cls}"/>'
            xx += w
        b += (f'<text x="{x0}" y="{yy + 68}" class="s ink2">train {sp[(c, "train")]} · '
              f'<tspan class="blue">dev {sp[(c, "dev")]}</tspan></text>')
    b += f'<text x="{x0}" y="{yb + 178}" class="s ink3">dev = task IDs của N20</text>'
    b += f'<text x="{x0}" y="{yb + 196}" class="s ink3">pool N19 chỉ chứa task của train</text>'
    svg("lab21-funnel.svg", 980, 330, b, "Phễu dữ liệu và cách tách")


def fig_rows():
    labels = ["get_shipment", "find_vehicles", "assign_vehicle", "trả lời"]
    b = '<text x="30" y="38" class="h ink">Một trajectory 4 quyết định → 4 dòng training</text>'
    b += '<text x="30" y="62" class="s ink3">Mỗi dòng kết thúc ở một quyết định; chỉ quyết định đó (xanh lá) được tính loss. Kết quả tool luôn là context.</text>'
    for i in range(4):
        y = 84 + i * 50
        b += f'<text x="30" y="{y + 24}" class="s ink2">dòng {i + 1}</text>'
        x = 90
        b += f'<rect x="{x}" y="{y}" width="150" height="34" rx="6" class="grey"/><text x="{x + 10}" y="{y + 22}" class="s ink">system + tools + user</text>'
        x += 156
        for j in range(i + 1):
            last = j == i
            b += (f'<rect x="{x}" y="{y}" width="124" height="34" rx="6" class="{"green" if last else "grey"}"/>'
                  f'<text x="{x + 8}" y="{y + 22}" class="m" style="{"fill:#fff;font-weight:700" if last else ""}">{labels[j]}</text>')
            x += 128
            if not last:
                b += f'<rect x="{x}" y="{y}" width="70" height="34" rx="6" class="tred"/><text x="{x + 8}" y="{y + 22}" class="s red">tool ↩</text>'
                x += 74
    b += ('<text x="30" y="298" class="s ink3">Vì sao không train cả trajectory một lần: template Qwen3 viết lượt assistant CUỐI kèm '
          '&lt;think&gt;&lt;/think&gt; rỗng, các lượt trước thì không.</text>'
          '<text x="30" y="318" class="s ink3">→ 3 trong 4 lượt sẽ được học sau một prefix không bao giờ xuất hiện lúc inference.</text>')
    svg("lab21-rows.svg", 1000, 336, b, "Một dòng training cho mỗi quyết định")


def fig_mask():
    m = MEASURED
    mf = ROOT / "results/mask_audit.json"
    if mf.exists():
        j = json.loads(mf.read_text())
        m = dict(m, row_tokens=j["n_tokens"], decision=j["per_mode"]["decision"], all_assistant=j["per_mode"]["all-assistant"])
    W = 900
    b = '<text x="30" y="38" class="h ink">Loss chỉ rơi vào vài chục token</text>'
    modes = [("decision (lab dùng)", m["decision"], "green"), ("mọi lượt assistant", m["all_assistant"], "gold"),
             ("everything (lỗi kinh điển)", m["row_tokens"], "red")]
    for i, (lab, n, col) in enumerate(modes):
        y = 70 + i * 62
        b += f'<rect x="30" y="{y}" width="{W}" height="30" rx="6" class="grey"/>'
        w = max(6, W * n / m["row_tokens"])
        b += f'<rect x="{30 + W - w:.0f}" y="{y}" width="{w:.0f}" height="30" rx="6" class="{col}"/>'
        b += (f'<text x="30" y="{y + 50}" class="b ink"><tspan style="font-weight:700">{n:,}</tspan> / {m["row_tokens"]:,} token '
              f'({100 * n / m["row_tokens"]:.1f}%) · {lab}</text>')
    b += ('<text x="30" y="262" class="s ink3">Một dòng tool-call thật, đếm bằng tokenizer Qwen3-0.6B.</text>'
          '<text x="30" y="280" class="s ink3">Mode "everything" tính loss cả lên tool result → model học tự viết observation.</text>')
    svg("lab21-mask.svg", 960, 298, b, "Số token được tính loss theo từng mode")


def fig_tokens():
    m = MEASURED
    b = '<text x="30" y="38" class="h ink">Mỗi call trả bao nhiêu token prompt</text>'
    rows = [("tool · base zero-shot", m["prompt_tool"]["zero"], 0), ("tool · base 4-shot", m["prompt_tool"]["zero"], m["prompt_tool"]["few"] - m["prompt_tool"]["zero"]),
            ("tool · adapted", m["prompt_tool"]["zero"], 0), ("sql · base 4-shot", m["prompt_sql"]["zero"], m["prompt_sql"]["few"] - m["prompt_sql"]["zero"]),
            ("sql · adapted", m["prompt_sql"]["zero"], 0)]
    sc = 560 / 1900
    for i, (lab, base, ex) in enumerate(rows):
        y = 64 + i * 46
        b += f'<text x="30" y="{y + 22}" class="b ink2">{lab}</text>'
        b += f'<rect x="230" y="{y}" width="{base * sc:.0f}" height="30" rx="6" class="blue" opacity=".8"/>'
        if ex:
            b += f'<rect x="{230 + base * sc:.0f}" y="{y}" width="{ex * sc:.0f}" height="30" rx="6" class="purple"/>'
        b += f'<text x="{240 + (base + ex) * sc:.0f}" y="{y + 22}" class="b ink" style="font-weight:700">{base + ex:,}</text>'
    b += ('<rect x="230" y="300" width="16" height="16" class="blue" opacity=".8"/><text x="252" y="313" class="s ink2">luật + schema (hợp đồng, luôn gửi)</text>'
          '<rect x="520" y="300" width="16" height="16" class="purple"/><text x="542" y="313" class="s ink2">ví dụ few-shot (adapter thay thế phần này)</text>')
    svg("lab21-tokens.svg", 900, 334, b, "Token prompt mỗi call")


def fig_results():
    files = {p.stem: json.loads(p.read_text()) for p in (ROOT / "results").glob("*.json")
             if p.stem.startswith(("base-", "adapted-", "export-"))}
    if not files:
        print("no step-3 results yet: lab21-results.svg not drawn")
        return
    order = sorted(files, key=lambda k: (files[k]["contract"], not k.startswith("base"), k))
    b = '<text x="30" y="38" class="h ink">pass^k trên cùng dev task IDs</text>'
    for i, k in enumerate(order):
        r = files[k]
        y = 60 + i * 40
        col = "blue" if k.startswith("base") else "gold" if k.startswith("adapted") else "teal"
        b += (f'<text x="30" y="{y + 20}" class="s ink2">{esc(k)}</text><rect x="280" y="{y}" width="{500 * r["pass_k"]:.0f}" '
              f'height="26" rx="6" class="{col}"/><text x="{290 + 500 * r["pass_k"]:.0f}" y="{y + 19}" class="b ink">'
              f'{r["pass_k"]:.2f} <tspan class="s ink3">({r["label"]}, k={r["k"]}, {r["n_tasks"]} task)</tspan></text>')
    svg("lab21-results.svg", 980, 80 + 40 * len(order), b, "Kết quả pass^k")


def fig_free():
    """Two ways in (data), the same four steps, two ways to measure (benchmark), one set of rules."""
    b = '<text x="30" y="38" class="h ink">Đường LogiX hay đường tự do: cùng bốn bước, cùng luật đo</text>'
    def card(x, y, w, h, tint, title, sub, col="ink"):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="{tint}"/>'
                f'<text x="{x + 16}" y="{y + 30}" class="b {col}" style="font-weight:700">{title}</text>'
                + "".join(f'<text x="{x + 16}" y="{y + 54 + 20 * i}" class="s ink2">{esc(t)}</text>' for i, t in enumerate(sub)))
    b += card(30, 62, 250, 96, "tint", "Dữ liệu LogiX", ["pool N19 có sẵn, 1,040 row", "mặc định, không cần chuẩn bị"])
    b += card(30, 172, 250, 118, "tpurple", "Dữ liệu của nhóm", ["trajectory N19 của nhóm", "dataset công khai bạn tìm", "tự viết / sinh có kiểm"], "purple")
    steps = [("1", "Mask audit", "--data"), ("2", "Train LoRA", "--data --model"), ("3", "So sánh", "--bench"), ("4", "Export", "--bench")]
    for i, (n, t, flag) in enumerate(steps):
        y = 62 + 58 * i
        b += (f'<rect x="330" y="{y}" width="300" height="48" rx="10" class="tblue"/>'
              f'<circle cx="356" cy="{y + 24}" r="14" class="blue"/><text x="356" y="{y + 29}" text-anchor="middle" class="s" '
              f'style="fill:#fff;font-weight:700">{n}</text><text x="380" y="{y + 29}" class="b ink" style="font-weight:700">{t}</text>'
              f'<text x="618" y="{y + 29}" text-anchor="end" class="m ink3">{flag}</text>')
    for y0 in (110, 230):
        b += f'<path d="M284 {y0} C305 {y0} 305 176 326 176" class="sink3" style="fill:none;stroke-width:2.5"/>'
    for y0 in (110, 230):
        b += f'<path d="M634 176 C655 176 655 {y0} 676 {y0}" class="sink3" style="fill:none;stroke-width:2.5"/>'
    b += card(680, 62, 270, 96, "tint", "Benchmark LogiX", ["dev 60 task, checker đọc database", "regression: SQL"])
    b += card(680, 172, 270, 118, "tgreen", "Benchmark của nhóm", ["harness N20 (episode())", "benchmark công khai", "tự viết + 8 scorer có sẵn"], "green")
    rules = ["mask đúng chỗ", "base: prompt tốt nhất", "cùng item, cùng k", "held-out: overlap 0", "có regression"]
    b += '<text x="30" y="330" class="b ink" style="font-weight:700">Luật không đổi:</text>'
    x = 160
    for r in rules:
        w = 9 + 7.4 * len(r)
        b += f'<rect x="{x}" y="312" width="{w:.0f}" height="28" rx="14" class="tgold"/><text x="{x + 10}" y="331" class="s ink">{esc(r)}</text>'
        x += w + 8
    svg("lab21-free.svg", 980, 360, b, "Hai đường vào, cùng bốn bước, cùng luật đo")


if __name__ == "__main__":
    fig_path(); fig_funnel(); fig_rows(); fig_mask(); fig_tokens(); fig_free(); fig_results()
