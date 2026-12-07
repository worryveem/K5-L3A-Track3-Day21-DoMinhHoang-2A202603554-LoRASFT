#!/usr/bin/env python3
"""Step 2 · Data + LoRA SFT (45′). One fixed config; judge it by held-out pass, not by loss.

    python steps/2_train.py                      # tool contract, r=16, α=32, all-linear, lr 2e-4, 1 epoch
    python steps/2_train.py --smoke              # 32 rows, a minute or two: check the pipeline first
    python steps/2_train.py --contracts tool sql # train both (then there is no untrained contract to regress on)

Free track (your own data, any chat model with a chat template):
    python steps/2_train.py --data data/custom/train.jsonl --out adapters/my-lora
    python steps/2_train.py --data hf:<dataset> --model <hf model id> --mask all-assistant

No GPU or short on time? Use the instructor's recorded adapter (label it "recorded" in step 3).
"""
import argparse

from _common import banner

from labkit.train import Config, train

ap = argparse.ArgumentParser()
ap.add_argument("--contracts", nargs="+", default=["tool"], choices=["tool", "sql"])
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--target", default="all-linear", help='"all-linear" or e.g. "q_proj,v_proj" (attention only)')
ap.add_argument("--out", default="adapters/n21-lora")
ap.add_argument("--batch", type=int, help="per-device batch (default 2 on CUDA, 1 elsewhere); lower it on OOM")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--data", help="free track: your dataset (JSONL path or hf:<name>[:split]); see labkit/custom.py")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="free track: any HF chat model (keep it small)")
ap.add_argument("--mask", default="last", choices=["last", "all-assistant"])
ap.add_argument("--max-length", type=int, default=1536)
a = ap.parse_args()

target = a.target if a.target == "all-linear" else a.target.split(",")
cfg = Config(contracts=tuple(a.contracts), r=a.r, alpha=a.alpha, lr=a.lr, epochs=a.epochs, target_modules=target,
             out=a.out + ("-smoke" if a.smoke else ""), batch_size=a.batch, max_rows=32 if a.smoke else None,
             data=a.data, mask=a.mask, model_id=a.model, max_length=a.max_length)
banner(f"train {a.data or cfg.contracts} · r={cfg.r} α={cfg.alpha} lr={cfg.lr} epochs={cfg.epochs} → {cfg.out}")
meta = train(cfg)
print(f"\nrows {meta['dataset']['rows']} · supervised {meta['dataset']['supervised_share']:.1%} of tokens · "
      f"{meta['trainable_params']:,} trainable params · {meta['wall_s'] / 60:.1f} min")
print("Loss giảm chưa nói lên điều gì. Bước 3 mới trả lời: model có làm đúng task trên dev không?")
