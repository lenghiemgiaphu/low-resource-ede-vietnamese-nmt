# Research Log — Ede–Vietnamese NMT (làm lại từ đầu, v1)

> File này là **nhật ký nghiên cứu**: nơi ghi lại *mọi thứ bạn làm, vì sao làm và kết quả ra sao*.
> Viết ngắn, viết ngay sau mỗi buổi làm việc, rồi `git commit`. Đừng viết lại lịch sử cho đẹp:
> lỗi đã phát hiện và cách sửa chính là phần có giá trị nhất của hồ sơ.

---

## 0. Câu hỏi nghiên cứu (v1) — sửa lại cho khớp thực tế của bạn

1. **RQ1 (dữ liệu):** Gióng hàng bài Ê Đê với bài tiếng Việt gốc có tạo ra cặp câu đáng tin hơn
   tham chiếu do LLM sinh không? (đo: tỉ lệ cặp đúng khi người bản ngữ kiểm tra mẫu.)
2. **RQ2 (mã đại diện):** Mã ngôn ngữ NLLB nào làm "đại diện" tốt nhất cho Ê Đê
   (`ind_Latn`, `zsm_Latn`, `ace_Latn`, `vie_Latn`, `eng_Latn`, hay token mới `ede_Latn`)?
   Giả thuyết: `ace_Latn` (Acehnese, cùng nhánh Chamic) ≥ `ind_Latn`.
3. **RQ3 (lượng dữ liệu):** Cần bao nhiêu cặp câu để vượt các baseline (chép đầu vào, zero-shot,
   từ điển, LLM few-shot)? (đo: đường cong theo kích thước dữ liệu, có khoảng tin cậy.)

## 1. Kế hoạch (tick `[x]` khi xong, ghi ngày)

**Giai đoạn 0 — Đóng băng và sửa (2 tuần đầu)**
- [ ] Gắn tag `v0.1-pilot` cho repo cũ
- [ ] Chạy `python src/check_lang_tags.py` và ghi kết quả vào mục 2
- [ ] `python src/prepare_legacy.py` + `python src/make_splits.py` (đã tạo split theo nhóm)
- [ ] Baseline chép đầu vào + NLLB zero-shot trên dev (hai hướng)
- [ ] Huấn luyện lại bằng `train.py` (thẻ ngôn ngữ đúng), so với kết quả v0

**Giai đoạn 1 — Dữ liệu tốt hơn (tháng 12–1)**
- [ ] Đọc thử 5 cặp bài (Ê Đê ↔ Việt) để kiểm chứng giả thuyết "bài Ê Đê dịch từ bài Việt"
- [ ] Điền `data/sources/url_pairs.csv`
- [ ] `scraper.py` cho cả hai ngôn ngữ → `align_sentences.py` → kiểm tay các dòng `needs_review`
- [ ] Xin phép/đọc điều khoản của nguồn (VOV4, Báo Đắk Lắk); ghi vào mục 3

**Giai đoạn 2 — Người bản ngữ (tháng 1–3)**
- [ ] Liên hệ ≥ 2 người nói Ê Đê (xem `docs/COLLABORATION_KIT.md`)
- [ ] Tập test vàng 300–500 câu do người bản ngữ dịch/sửa, **khóa lại**, không dùng để chỉnh mô hình
- [ ] Bản đồng ý tham gia + quy trình ẩn danh (kiểm tra quy định đạo đức của cuộc thi/trường)

**Giai đoạn 3 — Thí nghiệm (tháng 2–4)**
- [ ] Baseline: chép, zero-shot, từ điển, LLM few-shot
- [ ] Ablation mã đại diện (`run_ablation.py`, ≥ 3 seed)
- [ ] LoRA vs fine-tune toàn bộ; 600M vs 1.3B
- [ ] Đường cong theo kích thước dữ liệu
- [ ] Back-translation

**Giai đoạn 4 — Đánh giá người + phân tích lỗi (tháng 4–5)**
- [ ] Người bản ngữ chấm 100–200 câu (độ đủ nghĩa, độ trôi chảy)
- [ ] Phân loại lỗi, báo cả kết quả ngoài miền

**Giai đoạn 5 — Bài báo + công bố (tháng 5–7)**
- [ ] Viết bài, đăng arXiv
- [ ] Dataset + model lên Hugging Face (kèm datasheet, model card)
- [ ] Gửi workshop/hội nghị (kiểm tra hạn nộp hiện hành)

**Giai đoạn 6 — Tác động (song song)**
- [ ] Demo web có nút phản hồi; thử nghiệm với giáo viên/cộng đồng

## 2. Nhật ký thí nghiệm

### 2026-11-28 — Đọc lại dự án v0 và kiểm toán dữ liệu
- **Làm gì:** chạy `prepare_legacy.py` trên 408 cặp cũ.
- **Phát hiện:**
  - 408 dòng: 281 dòng (ID 1–281) có nguồn cào từ VOV4; 127 dòng (ID 282–408) **không rõ nguồn**
    (chỉ 1/127 xuất hiện trong dữ liệu cào thô).
  - 98 dòng ≤ 5 từ (kiểu từ điển), nên không dùng làm dev/test.
  - 14 câu dính từ ("lehanăn") do `get_text(strip=True)`; đã sửa tự động.
  - Khi so khớp bỏ dấu câu, **11 câu Ê Đê bị lặp** (vd ID 9↔381, 12↔382, 30↔386…) và **cả 11 cặp có bản dịch
    tiếng Việt khác nhau**. Tức là nhãn mâu thuẫn ngay trong dữ liệu, và bản v0 có thể đã để cả hai bản
    nằm ở hai phía train/validation.
  - Cách đánh giá v0: BLEU trên 15 câu đầu nằm trong train; split theo câu nên chiều ngược của cặp rò rỉ.
- **Quyết định:** split theo nhóm (khối 13 câu liên tiếp ≈ một bài), loại trùng, chỉ dùng câu ≥ 6 từ
  có nguồn `scraped_vov4` cho dev/test → train 324 / dev 39 / test 34 (chỉ để chạy thử quy trình;
  tham chiếu vẫn là *silver*).
- **Bước tiếp theo:** kiểm tra giả thuyết lỗi thẻ ngôn ngữ (bên dưới).

### 2026-11-__ — Kiểm tra thẻ ngôn ngữ (`check_lang_tags.py`)
- **Giả thuyết:** notebook v0 không đặt `tgt_lang`, nên nhãn mang thẻ của ngôn ngữ nguồn.
- **Kết quả (dán đầu ra của script vào đây):**
- **Kết luận:** đúng / sai / chưa rõ — vì sao:
- **Việc cần làm tiếp:**

### TEMPLATE — sao chép khối này cho mỗi thí nghiệm
### YYYY-MM-DD — Tên thí nghiệm
- **Giả thuyết:**
- **Thay đổi so với lần trước (chỉ nên đổi MỘT thứ):**
- **Cấu hình:** commit `____`, file config `____`, seed `____`, lệnh đã chạy:
- **Kết quả (dev):** BLEU ____ [CI ____], chrF++ ____ [CI ____], hướng ____
- **Nhận xét / lỗi hay gặp (dán 3 ví dụ cụ thể):**
- **Bước tiếp theo:**

## 3. Vấn đề phát hiện và cách sửa

| Ngày | Vấn đề | Bằng chứng | Cách sửa | Trạng thái |
|---|---|---|---|---|
| 2026-11-28 | Tham chiếu tiếng Việt do LLM sinh, mâu thuẫn giữa các bản | 11 cặp trùng Ê Đê nhưng khác Việt | Gióng hàng với bài Việt gốc + người bản ngữ kiểm | đang làm |
| 2026-11-28 | Rò rỉ dữ liệu (split theo câu, 2 chiều) | README v0 §3.3 | split theo nhóm, 1 cặp lưu 1 lần | đã sửa trong `make_splits.py` |
| 2026-11-28 | Từ dính do scraper | 14 câu "lehanăn" | `get_text(' ')` | đã sửa |
| 2026-11-28 | Nghi ngờ thẻ ngôn ngữ nhãn | chưa kiểm | `check_tags` tự động trong `train.py` | chờ kiểm chứng |

## 4. Câu hỏi cần hỏi người hướng dẫn / người bản ngữ
- Chuẩn chính tả Ê Đê nào VOV4/Báo Đắk Lắk dùng? Có biến thể nào khác (vd "čh" vs "ch")?
- Bài Ê Đê trên VOV4 có phải dịch từ bài tiếng Việt không? Tìm bài gốc ở đâu?
- Phạm vi nào của tiếng Ê Đê (đời sống, truyện cổ, giáo dục) đáng ưu tiên cho cộng đồng?

## 5. Liên hệ và tiến độ
| Ngày | Gửi cho ai | Nội dung | Phản hồi |
|---|---|---|---|
| | | | |
