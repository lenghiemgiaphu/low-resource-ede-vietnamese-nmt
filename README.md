# Ede–Vietnamese NMT (v1, làm lại từ đầu)

Dịch máy Ê Đê ↔ Việt bằng cách tinh chỉnh NLLB-200, với quy trình đánh giá chặt chẽ.
Phiên bản đầu (v0, proof-of-concept PIISE 2026) nằm trong `legacy/` và `docs/legacy/`.

**Bắt đầu ở đây:** [`docs/HUONG_DAN_TUNG_BUOC.md`](docs/HUONG_DAN_TUNG_BUOC.md) → ghi tiến độ vào [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

## Cấu trúc
```
configs/        cấu hình YAML (base.yaml, ablation_proxy.yaml)
src/
  utils.py              chuẩn hóa NFC, sửa lỗi dữ liệu, kiểm tra thẻ ngôn ngữ
  prepare_legacy.py     kiểm toán + gắn nhãn 408 cặp cũ
  make_splits.py        chia train/dev/test THEO NHÓM, chống rò rỉ
  scraper.py            cào câu từ URL (lưu URL, thứ tự; tôn trọng robots.txt)
  align_sentences.py    gióng hàng câu Ê Đê ↔ bài Việt gốc (Gale–Church + mỏ neo)
  check_lang_tags.py    kiểm tra giả thuyết lỗi thẻ ngôn ngữ của v0
  train.py              fine-tune NLLB (YAML, dừng sớm, LoRA, token mới tùy chọn)
  eval_mt.py            BLEU + chrF++ + khoảng tin cậy bootstrap, baseline "copy"
  run_ablation.py       thí nghiệm mã đại diện × nhiều seed
  plot_curves.py, translate.py
data/
  legacy/    408 cặp cũ + dữ liệu cào cũ (giữ nguyên)
  sources/   danh sách URL
  raw/ aligned/ splits/   dữ liệu sinh ra bởi các script
docs/        HUONG_DAN_TUNG_BUOC.md, RESEARCH_LOG.md, COLLABORATION_KIT.md, legacy/
notebooks/   colab_runner.ipynb
tests/       kiểm thử phần không cần GPU
legacy/      mã và notebook v0
```

## Trạng thái kiểm thử (trung thực)
- **Đã chạy và qua:** `utils`, `prepare_legacy`, `make_splits`, `align_sentences` (trên cặp câu thật), phần tách câu của `scraper`
  (`python -m pytest tests`).
- **Mới chỉ kiểm tra cú pháp, chưa chạy** (cần internet/GPU/thư viện): `check_lang_tags`, `train`, `eval_mt`, `translate`,
  phần tải web của `scraper`, tùy chọn LoRA và `new_lang_token`. Hãy chạy thử nhỏ trước (`--set epochs=1`) và sửa lỗi nếu có.

## Lưu ý dữ liệu
Dữ liệu cũ có tham chiếu tiếng Việt do LLM sinh (*silver*). Mọi kết quả trên dữ liệu này chỉ để chạy thử quy trình.
Số liệu đưa vào bài báo/hồ sơ phải dựa trên tập test do người bản ngữ kiểm tra.
Mã nguồn dùng giấy phép MIT (xem `LICENSE`); văn bản báo thuộc về nhà xuất bản của chúng.
