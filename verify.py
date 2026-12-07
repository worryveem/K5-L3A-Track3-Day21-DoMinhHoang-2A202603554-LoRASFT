#!/usr/bin/env python3
"""Check your submission before the deadline (23h59 GMT+7 on lab day). It checks deliverables, not how you built them.

    python verify.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R, S = ROOT / "results", ROOT / "submission"
rows = []


def check(name, ok, hint="", info=False):
    rows.append(("INFO" if info else "PASS" if ok else "FAIL", name, "" if ok else hint))


def load(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# 1 · mask audit
m = S / "mask_audit.md"
txt = m.read_text(encoding="utf-8") if m.exists() else ""
check("1 · submission/mask_audit.md có phần được tính loss", "```" in txt and "Phần được tính loss" in txt,
      "chạy: python steps/1_mask_audit.py   (đường tự do: --data <file>)")
note = txt.split("## Nhận xét của bạn")[-1] if "## Nhận xét của bạn" in txt else ""
note = re.sub(r"<!--.*?-->", "", note, flags=re.S).strip()
check("1 · mask audit có nhận xét của bạn (≥ 2 câu) và đã xoá dòng auto",
      len(re.findall(r"[.!?](\s|$)", note)) >= 2 and "<!-- auto -->" not in txt,
      "viết 3–5 câu ở cuối mask_audit.md, xoá dòng <!-- auto -->")

# 2/3 · comparison on the same IDs
cmp_ = load(R / "compare.json")
free = bool(cmp_) and cmp_.get("track") == "free"
check(f"đường đi: {'tự do (dữ liệu/benchmark của nhóm)' if free else 'LogiX'}", True, info=True)
check("3 · results/compare.json (base best prompt vs adapted)", cmp_ is not None,
      "chạy: python steps/3_compare.py --adapter <adapter>")
runs = {p.stem: load(p) for p in R.glob("*.json") if p.stem.startswith(("base-", "adapted-"))}
if cmp_:
    c = cmp_["trained_contract"]
    base = [r for k, r in runs.items() if k.startswith(f"base-{c}-")]
    ad = runs.get(f"adapted-{c}-zero")
    check("3 · base và adapted chấm trên CÙNG task IDs", bool(ad) and all(b["task_ids"] == ad["task_ids"] for b in base),
          "đừng đổi --limit giữa các run")
    check("3 · base có ít nhất 2 prompt mode (zero + few) để chọn baseline mạnh nhất", len(base) >= 2)
    has_reg = "regression" in cmp_ and cmp_["regression"]["base"] is not None
    if free and not has_reg:
        check("3 · không có regression check (--regress none): giải thích lý do trong REPORT", True, info=True)
    else:
        check("3 · có regression check trên thứ không được train", has_reg, "bỏ --regress none, hoặc đưa một benchmark khác")
    check("3 · mỗi run có nhãn live/recorded", all(r.get("label") in ("live", "recorded") for r in runs.values()))
    check(f"3 · pass^k: base {cmp_['pass_k']['base_best']} → adapted {cmp_['pass_k']['adapted']} "
          f"(không chấm theo ai thắng)", True, info=True)

# free track: data card + held-out evidence
if free:
    fc = load(R / "free_check.json")
    check("1 · results/free_check.json (bước 1 với --data)", fc is not None,
          "chạy: python steps/1_mask_audit.py --data <train> --bench <bench>")
    ov = (cmp_ or {}).get("overlap") or (fc or {}).get("overlap")
    check("3 · đã đo overlap train ↔ benchmark", ov is not None, "bước 3 cần --data (hoặc data/custom/train.jsonl)")
    if ov:
        check(f"3 · overlap exact/near/group = {ov['exact']}/{ov['near']}/{ov['same_group']} (nên là 0, hoặc giải thích)",
              True, info=True)
    dc = S / "DATA_CARD.md"
    dt = dc.read_text(encoding="utf-8") if dc.exists() else ""
    dholes = len(re.findall(r"\[(?:điền|viết|số)[^\]]*\]", dt))
    check("DATA_CARD.md đã điền (nguồn, license, cách làm sạch, benchmark đo gì)", dc.exists() and dholes == 0,
          f"còn {dholes} ô trống trong submission/DATA_CARD.md")

# 4 · export round-trip
ex = load(R / "export.json")
check("4 · results/export.json: file GGUF đã export được chạy lại trên dev", bool(ex) and len(ex["files"]) >= 2,
      "chạy: python steps/4_export.py --adapter <adapter>")
if ex:
    check("4 · GGUF mang chat template", ex.get("template_in_gguf", False))

# report
rep = S / "REPORT.md"
rt = rep.read_text(encoding="utf-8") if rep.exists() else ""
holes = len(re.findall(r"\[(?:điền|viết|số)[^\]]*\]", rt))
check("REPORT.md đã điền (không còn ô [điền …])", rep.exists() and holes == 0, f"còn {holes} ô trống")
if cmp_ and rt:
    nums = {f"{cmp_['pass_k']['base_best']:.2f}", f"{cmp_['pass_k']['adapted']:.2f}"}
    check("REPORT.md dùng đúng số pass^k trong results/compare.json", all(n in rt for n in nums),
          f"cần thấy {sorted(nums)} trong REPORT.md")

adapters = list(ROOT.glob("adapters/*/adapter_config.json"))
check(f"adapter trong repo: {[str(a.parent.relative_to(ROOT)) for a in adapters] or 'không có (dùng recorded?)'}",
      True, info=True)

w = max(len(n) for _, n, _ in rows)
for s, n, h in rows:
    print(f"{s:5} {n:<{w}}  {h}")
fails = sum(s == "FAIL" for s, _, _ in rows)
print(f"\n{fails} FAIL" if fails else "\nOK: đủ deliverable. Điểm nằm ở chất lượng so sánh và nhận xét, không ở ai thắng.")
sys.exit(1 if fails else 0)
