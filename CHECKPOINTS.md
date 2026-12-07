# LAB 21 · Checkpoints

Bốn checkpoint, tương ứng bốn bước trong [README.md](README.md). Mỗi checkpoint cho ra một thứ để nộp.
Đường tự do đi qua cùng bốn checkpoint, chỉ thêm cờ `--data`, `--bench`, `--scorer` (xem README, mục "Đường tự do").

## CP1 · Mask audit (15′)

**Làm gì**

```bash
python steps/1_mask_audit.py
python steps/1_mask_audit.py --mode everything
```

Đường tự do: `python steps/1_mask_audit.py --data my.jsonl --split 0.15 --scorer json`.

**Sản phẩm:** `submission/mask_audit.md` (kèm 3–5 câu nhận xét của nhóm) và `results/mask_audit.json`.

**Cần hiểu**
- Loss chỉ rơi vào quyết định cuối của dòng: `<tool_call>…</tool_call><|im_end|>`, khoảng 1–5% số token.
- Tool result không bao giờ mang loss. Nó là lời của thế giới, không phải của model.
- Prompt lúc inference phải là prefix của text lúc train.

**Tự kiểm tra:** `python verify.py` có hai dòng `PASS 1 · …`. Nhóm giải thích được cho người khác vì sao loại tool result khỏi loss.

## CP2 · Data + train (45′)

**Làm gì**

```bash
python steps/2_train.py --smoke     # 1–2 phút, kiểm tra pipeline
python steps/2_train.py             # LoRA r=16 α=32 all-linear, lr 2e-4, 1 epoch
```

Đường tự do: `python steps/2_train.py --data data/custom/train.jsonl --out adapters/my-lora`.
Hết giờ hoặc không có GPU thì dùng adapter tham chiếu của GV, gắn nhãn `recorded` ở CP3.

**Sản phẩm:** adapter trong `adapters/` (nộp bằng link). REPORT §2 ghi config, số dòng train và thời gian train.

**Cần hiểu**
- Pipeline: lọc theo verdict → khử trùng → mỗi quyết định một dòng → tách theo `task_id`.
- Task dev không bao giờ vào train. Script `assert` điều này.
- Loss giảm không có nghĩa là model làm đúng task, nên không chọn adapter theo loss.

**Tự kiểm tra:** smoke run chạy hết không lỗi. Thư mục adapter có `adapter_config.json`.

## CP3 · So sánh trên cùng dev task IDs (25′)

**Làm gì**

```bash
python steps/3_compare.py --adapter adapters/n21-lora                       # thêm --limit 20 nếu máy chậm
python steps/3_compare.py --adapter <adapter của GV> --label recorded       # nếu dùng adapter recorded
```

Đường tự do: thêm `--bench data/custom/dev.jsonl --scorer json`.

**Sản phẩm:** `results/base-*.json`, `results/adapted-*.json`, `results/compare.json`, `results/summary.md`, và bảng ở REPORT §3.

**Cần hiểu**
- Baseline cần thắng là prompt tốt nhất của base (`zero` hoặc `few`), không phải base zero-shot.
- pass^k là tỉ lệ task mà cả k lượt đều PASS. Token / task giải được tính cả token của các lượt hỏng.
- Regression đo contract không được train (SQL), để biết adapter có làm hỏng thứ khác không.

**Tự kiểm tra:** `verify.py` báo base và adapted chấm trên cùng task IDs, có ít nhất 2 prompt mode, có regression, có nhãn live/recorded.
Hai số pass^k trong REPORT khớp `compare.json`.

## CP4 · Export GGUF và chạy lại (20′)

**Làm gì**

```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30
```

**Sản phẩm:** `results/export.json` và REPORT §4. File GGUF nộp bằng link.

**Cần hiểu**
- Thứ tự export: merge (W + α/r·BA) → GGUF f16 → quantize Q8_0 / Q4_K_M.
- File GGUF mang theo chat template riêng. Vì vậy cần chạy lại dev slice và so với điểm trước export.

**Tự kiểm tra:** `verify.py` báo `export.json` có ít nhất 2 file và GGUF mang chat template.
REPORT nói rõ export có làm mất điểm hay không.
