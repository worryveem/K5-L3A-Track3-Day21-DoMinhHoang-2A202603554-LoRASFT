# LAB 21 · Quy định

## Dùng AI

- Được dùng trợ lý AI (Claude, ChatGPT, Copilot, Cursor, …) để viết code, đọc lỗi và hỏi khái niệm.
- Nhận xét trong `submission/mask_audit.md` và kết luận trong `submission/REPORT.md` phải là hiểu biết của nhóm. GV có thể hỏi lại bất kỳ thành viên nào.
- Ghi các công cụ AI đã dùng vào REPORT, ở dòng "Công cụ AI đã dùng".
- AI không được tạo hay sửa số liệu. Mọi con số phải đến từ `results/`.

## Hợp tác và sao chép

- Được trao đổi cách làm giữa các nhóm. Được dùng adapter `recorded` của GV, miễn là gắn nhãn đúng.
- Không chép `results/`, REPORT hay nhận xét mask audit của nhóm khác.
- Số liệu bịa hoặc lệch với `results/` bị trừ nặng (xem [RUBRIC.md](RUBRIC.md)).
- Dữ liệu và benchmark lấy từ nguồn ngoài (đường tự do) phải ghi nguồn và license trong `DATA_CARD.md`.

## Nộp muộn

- Deadline là 23h59 ngày lab (GMT+7). Coach có thể gia hạn tối đa 48h, nhưng phải xin trước deadline.
- Nộp muộn mà không được gia hạn: trừ 20% điểm cho mỗi 24h trễ. Trễ quá 48h thì không chấm.
- Bài được tính theo commit cuối cùng trước deadline. Commit sau deadline được tính là nộp muộn.

## API key và token

- `HF_TOKEN` và mọi khoá khác để trong biến môi trường, file `.env` hoặc Colab Secrets.
- **Không commit** những thứ này và không để chúng hiện trong output notebook.
- Lỡ commit một khoá thì revoke ngay. Xoá khỏi lịch sử git là chưa đủ.

## Trách nhiệm trong nhóm

- Mỗi thành viên ghi phần mình làm vào `TEAM.md`.
- GV có thể điều chỉnh điểm cá nhân theo đóng góp thực tế.
- Mỗi thành viên tự nộp link repo lên LMS (xem [SUBMISSION.md](SUBMISSION.md)).
