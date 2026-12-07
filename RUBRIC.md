# LAB 21 · Chấm thế nào

Chấm theo cách đo, không theo ai thắng. Adapter thua base nhưng đo trung thực vẫn được điểm tốt.
Đường LogiX và đường tự do được chấm theo cùng nguyên tắc. Đường tự do không được cộng điểm vì khó hơn, cũng không bị trừ vì dễ hơn: điểm cộng là ý tưởng có lý do và phép đo công bằng.

## Phần bắt buộc (100 điểm)

| Tiêu chí | Điểm | Câu hỏi người chấm đặt ra | Bằng chứng |
|---|---|---|---|
| **Mask audit** (CP1) | 15 | Nhóm có in và đọc mask trước khi train không? Có giải thích vì sao tool result bị loại không? | `submission/mask_audit.md` (phần nhận xét), `results/mask_audit.json` |
| **So sánh công bằng** (CP3) | 25 | Base có được prompt tốt nhất của nó không? Hai bên có chấm trên cùng task IDs, cùng k không? | `results/base-*.json`, `results/adapted-*.json`, `results/compare.json`, REPORT §3 |
| **Regression** (CP3) | 15 | Có đo contract không train không? Kết luận có khớp với số không? | `compare.json` → `regression`, REPORT §3 |
| **Round-trip sau export** (CP4) | 10 | File GGUF có được chạy lại trên dev không? Có so với điểm trước export không? | `results/export.json`, REPORT §4 |
| **Dữ liệu và held-out** (CP2) | 20 | *LogiX:* config, số dòng train, split theo `task_id` có ghi rõ không? *Tự do:* biết dữ liệu từ đâu, được phép dùng không, đã làm sạch gì? Benchmark đo đúng điều nhóm quan tâm không, có thật sự held-out không (số overlap)? Scorer có điểm mù nào, và nhóm có nói ra không? | REPORT §2, `submission/DATA_CARD.md`, `results/free_check.json` |
| **Trung thực** | 15 | Số trong REPORT có khớp `results/` không? Run nào live, run nào recorded? Giới hạn có được nói rõ không? | REPORT §5, nhãn `label` trong `results/*.json`, `python verify.py` |

Phần không chạy được nhưng được nói rõ trong REPORT thì không bị trừ ở tiêu chí đó.

## Trừ điểm

| Lỗi | Trừ |
|---|---|
| Số liệu bịa, hoặc số trong REPORT lệch với `results/` | 0 điểm tiêu chí Trung thực, và −30 |
| Benchmark trùng dữ liệu train (overlap ≠ 0) mà không khai | −15 |
| Bài nhóm thiếu `TEAM.md`, hoặc thiếu mục của một thành viên | −5 |
| Nộp muộn | theo [RULES.md](RULES.md) |

## Bonus (tối đa +10)

Bonus là **điểm lab** cho thí nghiệm thêm. Thuyết trình hay phát biểu trong buổi không được tính bonus. Tổng bonus tối đa +10.

| Thí nghiệm thêm | Điểm |
|---|---|
| Micro-sweep rank × learning rate (`--r 4/16/64`, `--lr 5e-5/2e-4/5e-4`), mỗi lần đổi một thứ, có bảng kết quả | +5 |
| Train cả hai contract (`--contracts tool sql`) và giải thích lúc đó đo regression bằng gì | +5 |
| So sánh `--target q_proj,v_proj` với all-linear ở số tham số tương đương | +3 |
| Thử export với `--no-template-kwargs` và giải thích điểm thay đổi | +2 |
