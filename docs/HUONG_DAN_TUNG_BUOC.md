# Hướng dẫn từng bước (đọc từ trên xuống)

## 0. "Nhật ký" là gì và nằm ở đâu?

**Nhật ký = một file văn bản bình thường: `docs/RESEARCH_LOG.md`.** Không phải phần mềm hay tính năng của VS Code.
- Trong repo cũ, `docs/Research_Notebook` là file **trống** (2 byte). Bản mới này đã có file đầy đủ, điền sẵn kế hoạch.
- Mở trong VS Code: *File → Open Folder → chọn thư mục `ede-vi-nmt`*, rồi bấm vào `docs/RESEARCH_LOG.md`.
  Bấm `Ctrl+Shift+V` để xem bản hiển thị đẹp.
- Cách dùng: sau mỗi buổi làm việc, thêm **một mục** ở phần "2. Nhật ký thí nghiệm" (giả thuyết → thay đổi →
  lệnh đã chạy → kết quả → bước tiếp). Rồi `git commit`.
- Để làm gì: (1) bạn không quên mình đã thử gì; (2) là chất liệu viết bài báo và bài luận; (3) chứng minh
  bạn thật sự làm, kể cả việc phát hiện và sửa lỗi; (4) hai bạn chia việc rõ ràng.

---

## 1. Chuẩn bị máy (một lần, khoảng 20 phút)

1. Giải nén `ede-vi-nmt.zip` vào một thư mục dễ nhớ.
2. Cài **Python 3.10+** và **VS Code** (cài thêm extension *Python* và *Jupyter*).
3. Mở thư mục trong VS Code, mở Terminal (menu *Terminal → New Terminal*), rồi tạo môi trường:

   Windows (PowerShell):
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install pandas pyyaml requests beautifulsoup4 matplotlib pytest
   ```
   macOS/Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install pandas pyyaml requests beautifulsoup4 matplotlib pytest
   ```
   Máy cá nhân **không cần** cài torch/transformers: phần nặng (huấn luyện, đánh giá mô hình) chạy trên Colab.
4. Kiểm tra mọi thứ ổn: `python -m pytest tests` → phải thấy 5 test PASS.
5. `git init`, rồi `git add .` và `git commit -m "Khởi tạo dự án v1"`. Tạo repo riêng trên GitHub và đẩy lên.
   (Ở **repo cũ**: `git tag v0.1-pilot` rồi `git push --tags` để giữ mốc lịch sử.)

## 2. Hai tuần đầu: sửa nền móng

### Bước A — Kiểm toán dữ liệu cũ (máy cá nhân, 5 phút)
```
python src/prepare_legacy.py
python src/make_splits.py
```
- Đọc `results/legacy_audit.json`. Đây là kết quả tôi đã chạy: 408 dòng, 127 dòng không rõ nguồn, 98 dòng ≤5 từ,
  11 câu Ê Đê bị lặp với bản dịch khác nhau, 14 lỗi dính từ.
- `data/splits/` giờ có `train/dev/test.csv` chia **theo nhóm**, không rò rỉ. Chỉ để chạy thử quy trình.
- Ghi những gì bạn thấy vào `RESEARCH_LOG.md` (mục 2).

### Bước B — Kiểm tra giả thuyết lỗi thẻ ngôn ngữ (Colab, 5 phút)
Mở `notebooks/colab_runner.ipynb` trên Colab (xem mục 4) và chạy ô *check_lang_tags*, hoặc `python src/check_lang_tags.py`.
Ghi kết quả (đúng/sai) vào nhật ký. Dù kết quả thế nào cũng là thông tin có giá trị.

### Bước C — Baseline (Colab)
```
python src/eval_mt.py --baseline copy --data data/splits/dev.csv --direction ede2vi --out results/copy_dev_ede2vi
python src/eval_mt.py --model facebook/nllb-200-distilled-600M --data data/splits/dev.csv --direction ede2vi --ede-code ind_Latn --out results/zeroshot_dev_ede2vi
```
Làm tương tự cho `--direction vi2ede`. Có con số "chép đầu vào" và "zero-shot" thì mới nói được mô hình học thêm gì.

### Bước D — Huấn luyện lại (Colab GPU)
```
python src/train.py --config configs/base.yaml --output runs/ind_s1 --seed 1 --set epochs=1   # chạy thử 1 epoch trước
python src/train.py --config configs/base.yaml --output runs/ind_s1 --seed 1
python src/eval_mt.py --model runs/ind_s1/best --data data/splits/dev.csv --direction ede2vi --out results/ind_s1_dev_ede2vi
python src/plot_curves.py --run runs/ind_s1 --out results/ind_s1_loss.png
```
Nếu báo hết VRAM: đặt `--set batch_size=1 grad_accum=8`. Nếu `train.py` báo "Thẻ ngôn ngữ sai" thì dừng và đọc thông báo.

## 3. Tháng 12–1: dữ liệu thật

### Bước E — Tìm bài gốc tiếng Việt
1. Lấy 5 bài Ê Đê trong `data/sources/ede_urls_v0.txt`. Với mỗi bài, tìm bài tiếng Việt cùng nội dung
   (cùng đài/trang, cùng ngày). Đọc thử xem có phải bản gốc không. **Chưa chắc**: đây là giả thuyết cần kiểm chứng.
2. Nếu đúng, điền các cặp URL vào `data/sources/url_pairs.csv` (hai cột `ede_url,vi_url`).
3. Hỏi người bản ngữ hoặc giáo viên Ê Đê: bài trên VOV4 có phải dịch từ tiếng Việt không?

### Bước F — Cào và gióng hàng
```
python src/scraper.py --urls data/sources/ede_urls_v0.txt --out data/raw/ede_sentences.csv --contact email_cua_ban@...
# tạo vi_urls.txt từ cột vi_url của url_pairs.csv, rồi:
python src/scraper.py --urls data/sources/vi_urls.txt --out data/raw/vi_sentences.csv --contact email_cua_ban@...
python src/align_sentences.py --ede data/raw/ede_sentences.csv --vi data/raw/vi_sentences.csv --out data/aligned/aligned_v1.csv
```
Mở `aligned_v1.csv`, lọc `needs_review=True`, đọc từng dòng và điền cột `verified` (ok / sửa / bỏ).
Chỉ dùng dòng đã `ok` hoặc đã sửa. Kiểm tra `robots.txt` và điều khoản của trang trước khi cào nhiều.

## 4. Chạy trên Google Colab
1. Nén thư mục dự án thành zip, tải lên Google Drive (`MyDrive/ede-vi-nmt.zip`).
2. Mở `notebooks/colab_runner.ipynb` trong Colab (*Runtime → Change runtime type → T4 GPU*), chạy từng ô theo thứ tự.
3. Colab xóa dữ liệu khi ngắt kết nối, nên ô cuối copy `runs/` và `results/` về Drive. Sau đó tải
   `results/*.json` về máy, commit vào git và viết nhật ký.

## 5. Từ tháng 1: người bản ngữ, thí nghiệm, bài báo
- Dùng `docs/COLLABORATION_KIT.md` (mẫu email, hướng dẫn dịch/chấm, đồng ý tham gia) để liên hệ người hướng dẫn và người bản ngữ.
- Thí nghiệm mã đại diện: `python src/run_ablation.py` (xem `configs/ablation_proxy.yaml`).
- Mọi thí nghiệm khác: copy `configs/base.yaml`, **đổi một tham số mỗi lần**, ghi nhật ký.

## 6. Quy tắc vàng (đọc lại mỗi tuần)
1. **Không bao giờ** dùng đầu ra của LLM làm đáp án trong dev/test.
2. **Dev** để chỉnh mô hình, **test chỉ chạy một lần** cho mô hình cuối cùng.
3. Mỗi con số đưa vào bài viết phải truy ra được: commit, config, seed, file kết quả.
4. Báo cáo ≥ 3 seed và khoảng tin cậy. Báo cả BLEU và chrF++, cả hai hướng dịch.
5. Ghi lỗi và cách sửa vào nhật ký. Đừng giấu.
6. Khai báo đầy đủ việc dùng AI (như bạn đã làm) và nguồn dữ liệu.

## 7. Thứ tự việc trong 14 ngày đầu
| Ngày | Việc |
|---|---|
| 1 | Cài môi trường, chạy test, `git init`, tag repo cũ, đọc `RESEARCH_LOG.md` |
| 2 | Bước A (kiểm toán) + ghi nhật ký |
| 3 | Bước B (thẻ ngôn ngữ) + ghi nhật ký |
| 4–5 | Bước C (baseline) |
| 6–7 | Bước D (huấn luyện lại 1 seed), so với v0 |
| 8–10 | Bước E: tìm và đọc 5 cặp bài; gửi 3–5 email tìm người hướng dẫn / người bản ngữ |
| 11–14 | Bước F trên 5 cặp bài; kiểm tay; cập nhật nhật ký, chốt kế hoạch tháng 1 |
