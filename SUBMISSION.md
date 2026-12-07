# LAB 21 · Nộp bài

## Hình thức

- **Bài nhóm, 1–3 người.** Nhóm 1 người được tính là bài cá nhân.
- Mỗi nhóm nộp **một repo** do trưởng nhóm tạo, kèm `TEAM.md` điền đủ mọi thành viên.
- **Mỗi cá nhân tự nộp link repo lên LMS**, kể cả khi làm nhóm. Ai không nộp link thì không có điểm.

## Đặt tên repo

Không dấu, không khoảng trắng, các phần ngăn cách bằng `-`. Ghi đúng lớp của bạn: `L3A` hoặc `L3B`.

| Hình thức | Mẫu | Ví dụ |
|---|---|---|
| Cá nhân (nhóm 1 người) | `K5-<L3A\|L3B>-Track3-Day21-HoTen-MSSV-LoRASFT` | `K5-L3A-Track3-Day21-NguyenVanA-2201234-LoRASFT` |
| Nhóm | `K5-<L3A\|L3B>-Track3-Day21-TenNhom-LoRASFT` | `K5-L3B-Track3-Day21-TeamAlpha-LoRASFT` |

Repo để public, hoặc private và mời GV/TA vào.

## Cấu trúc bài nộp

```text
<tên repo>/
├── TEAM.md                     # thành viên + phần đóng góp của từng người
├── submission/
│   ├── mask_audit.md           # CP1: do script sinh ra, kèm 3–5 câu nhận xét của nhóm
│   ├── REPORT.md               # CP2–CP4: báo cáo 1 trang, không còn ô [điền …]
│   └── DATA_CARD.md            # chỉ đường tự do
└── results/
    ├── mask_audit.json         # CP1
    ├── base-*.json, adapted-*.json   # CP3: từng run, có nhãn live/recorded
    ├── compare.json            # CP3
    ├── summary.md              # CP3
    ├── export.json             # CP4
    └── free_check.json         # chỉ đường tự do
```

Không commit adapter và file GGUF vì quá nặng. Đưa chúng lên Hugging Face hoặc Google Drive, rồi ghi link vào `submission/REPORT.md`.
Không commit token, `.env` hay khoá API (xem [RULES.md](RULES.md)).

## Nơi nộp và deadline

- **Nơi nộp:** LMS của khoá. Mỗi người nộp link repo ở bài LAB 21.
- **Deadline: 23h59 ngày lab, giờ Việt Nam (GMT+7).** Coach có thể gia hạn tối đa 48h. Gia hạn phải xin trước deadline.
- Nên đẩy bản đầu lên repo trong buổi (12:45–13:00) để GV xem nhanh. Bản cuối là commit cuối cùng trước deadline.
- Nộp muộn: xem [RULES.md](RULES.md).

## Checklist trước khi nộp

- [ ] `python verify.py` không còn dòng `FAIL`
- [ ] `submission/mask_audit.md` có nhận xét của nhóm và đã xoá dòng `<!-- auto -->`
- [ ] `submission/REPORT.md` không còn ô `[điền …]`, và hai số pass^k khớp `results/compare.json`
- [ ] Mỗi run có nhãn `live` hoặc `recorded` đúng sự thật
- [ ] Đã commit `results/` (`git status` không còn file kết quả chưa add)
- [ ] Link adapter và GGUF trong REPORT mở được
- [ ] Đường tự do: `submission/DATA_CARD.md` đã điền, số overlap là 0 hoặc có giải thích
- [ ] `TEAM.md` đủ thành viên, MSSV và phần đóng góp của từng người
- [ ] Tên repo đúng mẫu, GV/TA truy cập được
- [ ] **Mỗi thành viên** đã nộp link repo lên LMS

Cách chấm: [RUBRIC.md](RUBRIC.md).
