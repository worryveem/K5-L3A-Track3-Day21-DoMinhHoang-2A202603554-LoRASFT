# LAB 21 · Báo cáo

Cá nhân: Đỗ Minh Hoàng (2A202603554) · Lớp: L3A · Đường: LogiX · Model: Qwen/Qwen3-0.6B
Adapter và GGUF: [Google Drive cá nhân](https://drive.google.com/drive/folders/1rcuGlOBoSOKbFfKVBdk9ltFsE3vc5PD2?usp=sharing) 

## 1 · Mask audit

CP1 kiểm tra mẫu A-0002 ở lượt quyết định 3/4. Có 37/1194 token chịu loss; tool result không chịu loss và prompt inference là prefix hợp lệ của mẫu huấn luyện. Xem số liệu và nhận xét cá nhân tại `results/mask_audit.json` và `submission/mask_audit.md`.

## 2 · Huấn luyện

Tôi đã tự huấn luyện adapter LoRA cho contract `tool`; run được ghi nhãn `live` trong `results/adapted-tool-zero.json`. Adapter và metadata huấn luyện được lưu ở Google Drive phía trên. Các kết quả train cần đối chiếu với metadata trong artifact nếu cần xem cấu hình chi tiết.

## 3 · Base, adapted và regression

So sánh dùng cùng 60 dev task IDs, k=3, nhiệt độ 0.7. Base được thử với prompt zero và few; few là baseline mạnh nhất. Số liệu dưới đây lấy từ `results/compare.json` và các JSON từng run.

| Run | Contract / prompt | pass^1 | pass^k | Format | Tokens / solved |
|---|---|---:|---:|---:|---:|
| Base tốt nhất | tool / few | 0.30 | 0.27 | 1.00 | 13283 |
| Adapted | tool / zero | 0.98 | 0.95 | 1.00 | 3423 |
| Base | SQL / few | 0.28 | 0.17 | 0.68 | 1816 |
| Adapted | SQL / few | 0.34 | 0.23 | 0.96 | 1501 |

Trên contract `tool`, pass^k tăng từ 0.2667 lên 0.95 và tokens mỗi task giải được giảm từ 13283 xuống 3423. Trên SQL không dùng để train, pass^k tăng từ 0.1667 lên 0.2333; đây là chênh lệch nhỏ trên tập dev nên chưa đủ để kết luận có cải thiện ổn định.

## 4 · Export

GGUF được đánh giá trên cùng 30 task, k=3. `results/export.json` ghi nhận chat template có trong GGUF và các file đều có format 1.00.

| File | Kích thước (MB) | pass^k |
|---|---:|---:|
| HF trước export | — | 0.9667 |
| n21-f16.gguf | 1198.2 | 0.9667 |
| n21-Q8_0.gguf | 639.4 | 0.9667 |
| n21-Q4_K_M.gguf | 396.7 | 0.9333 |

F16 và Q8_0 giữ nguyên pass^k trên slice này; Q4_K_M thấp hơn 0.0334. Kết quả export là một slice 30 task, không đại diện cho mọi task.

## 5 · Giới hạn

Đánh giá dựa trên một lần train, 60 task cho so sánh và 30 task cho export. Các run được gắn nhãn `live`; kết quả chỉ phản ánh các task IDs và thiết lập trong JSON, nên không khẳng định khả năng tổng quát ngoài tập đánh giá này.