# Các nguồn dữ liệu

| | Kho cũ (v0) | NIRVLab/rhade-vietnamese-mt | ViKhoMT |
|---|---|---|---|
| Ngôn ngữ | Ê Đê–Việt | Ê Đê–Việt | K'Ho–Việt |
| Số cặp | 408 | 17.092 (thẻ mô tả ghi 17.097) | 10.027 |
| Nguồn | 281 câu tin VOV4; 127 không rõ | Từ điển, Kinh Thánh, hội thoại, tin (suy từ nội dung) | Theo bài báo LREC 2026 |
| Phía tiếng Việt | **Gemini sinh**, chưa có người bản ngữ kiểm | Không rõ cho từng dòng | Theo bài báo |
| Giấy phép | Bài gốc thuộc VOV | CC BY-NC 4.0; phần gốc thuộc bên thứ ba | Chỉ cho nghiên cứu |
| Trong repo | `data/legacy`, `data/aligned` | Không. Tải bằng `src/fetch_nirvlab.py` | Không |
| Dùng làm đáp án test? | **Không** | Được, sau khi chia sạch, và phải nêu hạn chế | Chỉ tính thống kê |

## NIRVLab: những gì đã kiểm (revision `dfbbffa0…`)
- 35% là mục từ ≤ 3 từ, 40% giống Kinh Thánh, 13% là câu ghép khuôn, 12% loại khác. Nhãn do **máy** gán, độ
  chính xác chưa đo: đọc tay `data/external/strata_check_120.csv` rồi điền cột `human_label`.
- Một số câu khuôn có vẻ vô nghĩa. [GIẢ THUYẾT] Chúng được sinh tự động; cần người bản ngữ xác nhận.
- Có câu nhạy cảm về chính trị và tôn giáo. Không đưa ví dụ vào báo cáo mà chưa đọc kỹ.
- Kho nhỏ, không phải "khổng lồ": chỉ khoảng 11.000 dòng dài hơn 3 từ.

## Chữ Ê Đê trong Unicode
`ơ̆ ư̆ ô̆ ê̆` không có ký tự dựng sẵn, nên NFC vẫn để lại dấu rời U+0306. Trong Python, `\w+` cắt đôi những từ này
(28% số câu trong kho NIRVLab có ít nhất một từ như vậy). Luôn dùng `WORD` trong `src/utils.py`.
