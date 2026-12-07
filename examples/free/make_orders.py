#!/usr/bin/env python3
"""Tiny synthetic free-track example: Vietnamese chat orders → one JSON object (tuỳ chọn, chỉ để xem định dạng).

    python examples/free/make_orders.py                       # writes examples/free/orders.jsonl (240 lines)
    python steps/1_mask_audit.py --data examples/free/orders.jsonl --split 0.2 --scorer json
    python steps/2_train.py --data data/custom/train.jsonl --out adapters/orders-lora
    python steps/3_compare.py --adapter adapters/orders-lora --bench data/custom/dev.jsonl --scorer json

Every message is generated from templates (no real customer, shop or address). `group` = the template,
so a split by group keeps paraphrases of one template on one side.
"""
import json
import random
from pathlib import Path

SYSTEM = ('Trích đơn hàng từ tin nhắn thành đúng một JSON: {"san_pham": str, "so_luong": int, '
          '"tinh": str, "giao_nhanh": bool}. Không giải thích.')
PRODUCTS = ["áo thun", "nồi chiên", "bình giữ nhiệt", "tai nghe", "ốp lưng", "sạc dự phòng", "giày chạy", "balo"]
PROVINCES = ["Hà Nội", "Đà Nẵng", "Cần Thơ", "Huế", "Hải Phòng", "Nha Trang", "Vinh", "Đà Lạt"]
NUM_WORDS = {1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm"}
TEMPLATES = [
    "shop ơi lấy cho mình {n} {p}, ship về {t} {f}",
    "cho e đặt {n} cái {p} nha, địa chỉ {t}. {f}",
    "{p} còn hàng ko ạ? mình lấy {n}, gửi {t} {f}",
    "đặt hàng: {p} x{n} - giao {t} - {f}",
    "mình ở {t}, muốn mua {n} {p}. {f}",
    "Chị ơi em lấy {n} {p} màu bất kỳ, nhận ở {t} {f}",
]
FAST = ["cần gấp trong ngày", "giao hỏa tốc giúp mình", "ship nhanh nha"]
SLOW = ["không vội", "giao thường là được", ""]


def main(n=240, seed=21):
    rng = random.Random(seed)
    out = Path(__file__).with_name("orders.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for i in range(n):
            ti = rng.randrange(len(TEMPLATES))
            qty, prod, prov = rng.randint(1, 5), rng.choice(PRODUCTS), rng.choice(PROVINCES)
            fast = rng.random() < .4
            qtxt = NUM_WORDS[qty] if rng.random() < .3 else str(qty)
            msg = TEMPLATES[ti].format(n=qtxt, p=prod, t=prov, f=rng.choice(FAST if fast else SLOW)).strip()
            ans = json.dumps({"san_pham": prod, "so_luong": qty, "tinh": prov, "giao_nhanh": fast}, ensure_ascii=False)
            f.write(json.dumps({"id": f"ord-{i:04d}", "group": f"tpl{ti}-{prod}", "system": SYSTEM,
                                "prompt": msg, "completion": ans}, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({n} lines)")


if __name__ == "__main__":
    main()
