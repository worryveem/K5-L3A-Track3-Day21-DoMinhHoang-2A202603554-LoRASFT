# LAB 21 · LoRA SFT trên model 0.6B vs base cùng cỡ

**Câu hỏi của buổi lab: model nhỏ đã fine-tune có thắng được chính nó khi dùng prompt tốt nhất không, trên cùng bộ task dev?**

Model `Qwen/Qwen3-0.6B` (Apache-2.0) · dữ liệu: trajectory LogiX-VN từ N19 (LogiX-VN là công ty hư cấu, mọi dữ liệu là synthetic)
· 105 phút trong buổi (11:00–12:45) · nộp bản đầu 12:45–13:00 · **hạn chót 23h59 ngày lab (GMT+7)**.

> **Hình thức: bài nhóm, 1–3 người** (nhóm 1 người là bài cá nhân). Nhóm nộp một repo của trưởng nhóm, kèm [TEAM.md](TEAM.md).
> **Mỗi cá nhân tự nộp link repo lên LMS**, kể cả khi làm nhóm. Deadline 23h59 ngày lab, giờ Việt Nam (GMT+7); coach có thể gia hạn tối đa 48h.
> Cách nộp và đặt tên repo: [SUBMISSION.md](SUBMISSION.md) · Checkpoint: [CHECKPOINTS.md](CHECKPOINTS.md) · Chấm: [RUBRIC.md](RUBRIC.md) · Quy định: [RULES.md](RULES.md).

![Bốn bước: mask audit, train, so sánh, export](assets/lab21-path.svg)

Đi theo một đường thẳng. Mỗi bước là một lệnh và cho ra một thứ để nộp. Script trong `steps/` là **starter tuỳ chọn**:
bạn được viết lại bằng TRL, Unsloth hay code của mình, miễn là nộp đủ bốn thứ ở cuối trang và đo trung thực.

**Hai cách đi, chọn một.** Đường LogiX (mặc định) dùng dữ liệu và benchmark có sẵn bên dưới. **Đường tự do**: nhóm mang
dữ liệu của mình, benchmark của mình, hoặc cả hai (từ N19, N20, hay tự tìm), qua cùng bốn bước với cùng luật đo.
Xem [Đường tự do](#đường-tự-do-dữ-liệu-và-benchmark-của-nhóm).

## Hai contract của "Trợ lý Vận hành"

| Contract | Model phải làm | Chấm bằng |
|---|---|---|
| **A · tool-call JSON** (mặc định để train) | gọi 6 tool (`get_shipment`, `find_vehicles`, `assign_vehicle`, `update_status`, `notify_customer`, `create_ticket`) theo 5 luật vận hành | chạy tool thật trên SQLite rồi đọc **state cuối** của database |
| **B · text-to-SQL** (regression check) | viết một câu `SELECT` SQLite trong khối ```` ```sql ```` | **chạy** câu SQL và so tập kết quả với đáp án |

Train contract A, đo contract B để biết adapter có làm hỏng thứ không được train không.

## 0 · Chuẩn bị (làm trước buổi, không tính vào 105′)

```bash
git clone https://github.com/VinUni-AI20k/K5-L34-Track3-Day21-LoRA-SFT-Lab-Student.git && cd K5-L34-Track3-Day21-LoRA-SFT-Lab-Student
pip install -r requirements.txt          # Colab: mở notebooks/Lab21_colab.ipynb, Runtime → T4 GPU
python -m pytest -q tests                 # 43 test, không cần GPU
```

Máy: Colab T4 miễn phí là đủ. Mac (MPS) và CPU chạy được các bước 1, 3, 4. Train trên CPU rất chậm (≈ 5 giây/dòng), nên dùng adapter recorded.

## 1 · Mask audit (CP1, 15′): in ra token nào mang loss, trước khi train

```bash
python steps/1_mask_audit.py              # một dòng tool-call; xanh = tính loss, xám = context
python steps/1_mask_audit.py --mode everything
```

![Số token được tính loss theo từng mode](assets/lab21-mask.svg)

Kết quả: file `submission/mask_audit.md`. Viết thêm 3–5 câu nhận xét vào cuối file. Ba điều cần thấy:

- loss chỉ rơi vào **quyết định cuối** của dòng: một `<tool_call>…</tool_call><|im_end|>`, khoảng 1–5% số token (3.1% ở row mẫu);
- **tool result không bao giờ mang loss**, vì đó là lời của thế giới chứ không phải của model; train lên nó là dạy model tự bịa observation;
- prompt lúc inference phải là **prefix** của text lúc train (script `assert` điều này).

## 2 · Data + train (CP2, 45′)

![Phễu dữ liệu và cách tách](assets/lab21-funnel.svg)

```bash
python steps/2_train.py --smoke           # 32 dòng, 1–2 phút: kiểm tra pipeline trước
python steps/2_train.py                   # contract A, LoRA r=16 α=32 all-linear, lr 2e-4, 1 epoch
```

Pipeline: lọc theo verdict của checker → khử trùng → **mỗi quyết định một dòng** → tách theo `task_id`
(task dev không bao giờ vào train; script `assert` điều này).

![Một dòng training cho mỗi quyết định](assets/lab21-rows.svg)

Một cấu hình cố định. Đừng chọn adapter theo loss: loss giảm không có nghĩa là model làm đúng task. Bước 3 mới trả lời câu đó.
**Hết giờ hoặc không có GPU?** Dùng adapter tham chiếu của GV và ghi nhãn `recorded` ở bước 3.

## 3 · So sánh trên cùng dev task IDs (CP3, 25′)

```bash
python steps/3_compare.py --adapter adapters/n21-lora              # thêm --limit 20 nếu máy chậm
python steps/3_compare.py --adapter <adapter của GV> --label recorded
```

- **Base** được thử prompt `zero` và `few` (4 ví dụ); thêm `--many` cho many-shot. Prompt tốt nhất của base là baseline cần thắng.
- **Adapted** chạy prompt `zero`. Ví dụ đã nằm trong weights, còn luật và schema vẫn ở trong prompt vì chúng là contract.
- Mỗi task chạy k = 3 lượt. **pass^k** = tỉ lệ task mà **cả k lượt** đều PASS (τ-bench). Kèm theo **token / task giải được** = mọi token đã tiêu (prompt + output, tính cả lượt hỏng) ÷ số lượt PASS, và **regression** trên contract B (cùng prompt few-shot, chỉ khác adapter).
- Nhãn `recorded` nghĩa là **adapter do GV train** (bạn hết giờ hoặc không có GPU); phần chấm vẫn chạy live trên máy bạn. `results/*.json` ghi `adapter_origin` và từng lượt chạy (`trials`) để ai cũng tính lại được.

![Token prompt mỗi call](assets/lab21-tokens.svg)

Kết quả: `results/*.json`, `results/compare.json`, `results/summary.md`.

## 4 · Export GGUF và chạy lại (CP4, 20′)

```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30   # port 8090; thêm --port nếu bận
```

merge (W + α/r·BA) → `convert_hf_to_gguf.py` → GGUF f16 → `llama-quantize` Q8_0 / Q4_K_M → `llama-server --jinja`
→ chạy lại dev slice và so với điểm trước export. File GGUF mang theo **bản chat template riêng của nó**, nên file đã export
là một model mới cho tới khi dev slice nói khác. llama.cpp được pin ở build `b12977`: macOS `brew install llama.cpp`; trên Linux/Colab
script tự tải bản build sẵn.

Thử thêm: `--no-template-kwargs` (không gửi `enable_thinking=false`). Điểm thay đổi thế nào?

## Đường tự do: dữ liệu và benchmark của nhóm

![Hai đường vào, cùng bốn bước, cùng luật đo](assets/lab21-free.svg)

Câu hỏi của buổi lab giữ nguyên, nhưng trên bài toán của nhóm: **fine-tune có thắng được prompt tốt nhất của chính
model đó không, trên benchmark của nhóm?** Nhóm tự chọn bài toán, dữ liệu, cách chấm, thậm chí một model nhỏ khác có chat
template. Không có đáp án đúng. Chọn trước buổi học, vì 105′ chỉ đủ để train và đo.

**Mang gì cũng được, miễn là đo được:**

| Bạn có | Dùng thế nào |
|---|---|
| Trajectory N19 của môi trường nhóm tự dựng | dataset dạng `messages` (có `tool`) · benchmark là môi trường đó, qua hàm `episode()` |
| Harness N20 của nhóm | bọc vào `episode(chat, item)` (xem `examples/free/bench_episode.py`) |
| Dataset công khai bạn tìm được (Hugging Face, Kaggle, …) | `--data hf:<tên>` hoặc file JSONL; **kiểm tra license** |
| Benchmark công khai | file JSONL + một scorer có sẵn, hoặc `score()` của bạn |
| Chưa có gì | tự viết hoặc sinh 200–500 example có kiểm, như `examples/free/make_orders.py` |

**Định dạng** (đầy đủ ở đầu `labkit/custom.py`):

```jsonc
// dataset: mỗi dòng một example, một trong các dạng
{"messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}], "group": "…"}
{"prompt": "…", "completion": "…", "system": "…"}
{"instruction": "…", "input": "…", "output": "…"}
// benchmark: mỗi dòng một item
{"id": "q1", "prompt": "…", "reference": "…", "scorer": "exact"}
```

Scorer có sẵn: `exact` · `contains` · `regex` · `number` · `choice` (trắc nghiệm) · `json` (khớp key) · `tool_call` · `chrf`
(dịch, viết lại; PASS khi ≥ 0.5). Cần cách chấm riêng thì viết `score(item, reply)` trong một file `.py`.

**Cùng bốn lệnh, thêm cờ:**

```bash
python steps/1_mask_audit.py --data my.jsonl --split 0.15 --scorer json     # tách theo group → data/custom/{train,dev}.jsonl
python steps/1_mask_audit.py --data data/custom/train.jsonl --bench my_bench.py   # hoặc benchmark riêng: kiểm overlap
python steps/2_train.py      --data data/custom/train.jsonl --out adapters/my-lora   # thêm --model <id> nếu đổi model
python steps/3_compare.py    --adapter adapters/my-lora --bench data/custom/dev.jsonl --scorer json
python steps/4_export.py     --adapter adapters/my-lora --bench data/custom/dev.jsonl --scorer json
```

Thử nhanh với ví dụ có sẵn: `python examples/free/make_orders.py`, rồi chạy bốn lệnh trên với `--data examples/free/orders.jsonl`.

**Luật đo không đổi:**

- **Mask đúng chỗ.** Bước 1 in ra phần mang loss trên dữ liệu của bạn. Lượt `tool` không bao giờ mang loss.
- **Base được prompt tốt nhất.** Bước 3 chạy base `zero` và `few` (4 example train, đặt thành các lượt chat thật) rồi lấy cái tốt hơn.
- **Cùng item, cùng k** cho base và adapted. pass^k và token / item giải được tính như đường LogiX.
- **Held-out thật.** Bước 1 và 3 đếm item benchmark trùng (exact), gần trùng (≥ 60% cụm 8 từ) hoặc cùng `group` với dữ liệu train. Con số này nên là 0. Nếu khác 0 thì ghi lý do.
- **Regression.** Mặc định đo LogiX SQL (thứ adapter không được train). Muốn đo thứ khác thì dùng `--regress <benchmark>`. Dùng `--regress none` thì phải giải thích trong REPORT.

Nộp thêm `submission/DATA_CARD.md`: nguồn, license, cách làm sạch, benchmark đo gì, scorer có thể sai ở đâu.

**Gợi ý để bắt đầu (không bắt buộc):** chuẩn hoá địa chỉ hoặc số tiền tiếng Việt · trích hoá đơn, đơn hàng thành JSON ·
phân loại ticket chăm sóc khách hàng · text-to-SQL cho database nhóm tự dựng · gọi tool trong môi trường N19 của nhóm ·
trắc nghiệm luật giao thông (`choice`) · giải toán có lời văn (`number`) · viết lại văn bản theo style guide (`chrf`).
Model khác: chọn model nhỏ (≤ 1.5B) có chat template, giấy phép cho phép fine-tune, và chạy được trên T4.

## Nộp

| Thứ cần nộp | Ở đâu |
|---|---|
| Mask audit kèm nhận xét | `submission/mask_audit.md` |
| Bảng base (prompt tốt nhất) vs adapted: pass^k, token / task giải được, regression; nhãn live/recorded | `results/` + `submission/REPORT.md` |
| Round-trip sau export | `results/export.json` |
| Adapter + file GGUF | để link (Drive/HF) trong REPORT, không commit |
| Thành viên và đóng góp | `TEAM.md` |
| Đường tự do: data card | `submission/DATA_CARD.md` |

```bash
python verify.py      # kiểm tra deliverable, không chấm ai thắng
```

Cấu trúc nộp, đặt tên repo, deadline và checklist: [SUBMISSION.md](SUBMISSION.md). Cách chấm: [RUBRIC.md](RUBRIC.md). Adapter thua base nhưng đo trung thực vẫn được điểm tốt.

## Tuỳ chọn (bonus, tối đa +10)

Điểm từng thí nghiệm: xem mục Bonus trong [RUBRIC.md](RUBRIC.md).


- Micro-sweep rank × learning rate (`--r 4/16/64`, `--lr 5e-5/2e-4/5e-4`), mỗi lần đổi một thứ.
- `--target q_proj,v_proj` (chỉ attention) với số tham số tương đương: "LoRA Without Regret" nói gì?
- Train cả hai contract (`--contracts tool sql`). Lúc đó regression check đo bằng gì?
- Dùng trajectory N19 của chính nhóm theo định dạng LogiX: mỗi dòng cần `task_id`, `contract`, `user`, `messages`, `verdict.ok`. Dữ liệu dạng khác thì đi [đường tự do](#đường-tự-do-dữ-liệu-và-benchmark-của-nhóm).

## Repo có gì

| Thư mục | Nội dung |
|---|---|
| `logix/` | thế giới LogiX: SQLite sinh từ seed, 6 tool, task của hai contract, checker đọc state cuối |
| `labkit/` | `prompts.py` (mọi prompt, một định nghĩa) · `data.py` (dòng + mask) · `train.py` · `evaluate.py` · `generate.py` · `export.py` · `custom.py` (đường tự do: định dạng, scorer, overlap) |
| `examples/free/` | ví dụ đường tự do: `make_orders.py` (dataset JSON nhỏ) · `bench_episode.py` (benchmark nhiều lượt có tool) |
| `steps/` | bốn bước ở trên |
| `data/` | `tasks.jsonl` (840 task: train + dev) · `trajectories.jsonl` (pool N19: expert + lượt hỏng, có verdict) |
| `guide/index.html` | **guide tương tác** (mở offline trong trình duyệt) |
| `tools/` | `make_figures.py` (vẽ hình README) |

## Guide tương tác

Mở [`guide/index.html`](guide/index.html) trong trình duyệt. Guide có mỗi bước một trang, vài trang "hiểu thêm" có tương tác
(mask, LoRA, pass^k, export) và phần hỏi đáp.
