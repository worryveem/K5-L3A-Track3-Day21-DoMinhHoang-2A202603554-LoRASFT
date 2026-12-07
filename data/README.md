# data/ · thẻ dữ liệu

Sinh bằng script của GV (seed cố định); học viên không cần sinh lại.
Mọi dữ liệu là synthetic: LogiX-VN là công ty hư cấu.

| File | Nội dung |
|---|---|
| `tasks.jsonl` | 840 task: 420 tool-call + 420 text-to-SQL. Mỗi contract chia 360 train / 60 dev |
| `trajectories.jsonl` | "pool N19": 1,058 lượt chạy trên task **train** (expert + lượt hỏng có chủ đích), mỗi lượt có `verdict` của checker |

**Split theo nhóm, không theo dòng.** Mọi row của một task nằm chung một split; task SQL có cùng đáp án
(`gold_sql`) cũng chung một split (113 nhóm, 0 nhóm vắt qua hai split). Dev đứng thay cho dev task IDs của N20.

**Bước 2 phải lọc theo verdict:** 1,058 → 782 PASS (399 tool + 383 SQL) → 727 sau khi bỏ trùng
→ 1,040 row tool-call + 367 row SQL (mỗi quyết định một row).

## Lịch sử checker (đọc trước khi tin một verdict)

| Bản | Thêm gì | Vì sao |
|---|---|---|
| v1 | chấm bằng state cuối của database | |
| v2 | grounding: task chỉ đọc (lookup, từ chối huỷ) phải có `get_shipment` của đúng lô trước câu trả lời | v1 cho qua 16 trajectory không hề nhìn database (12 lookup + 4 từ chối huỷ) |
| v3 | không gán xe / đổi trạng thái trước `get_shipment`; tin nhắn không rỗng; câu cuối không được nói "đã huỷ / đã gán / đã gửi / đã mở ticket" khi database không đổi tương ứng; lookup phải nêu **đúng một** trạng thái; SQL phải nằm trong **đúng một** khối ```` ```sql ```` | peer review tái hiện được từng lỗ; 58 trajectory "nói một đằng, DB một nẻo" giờ bị loại. Mỗi lỗ có một test trong `tests/` |

Bộ lọc verdict chỉ tốt bằng checker. Trước khi train trên pool của chính nhóm, đọc 10 row PASS ngẫu nhiên bằng mắt.
