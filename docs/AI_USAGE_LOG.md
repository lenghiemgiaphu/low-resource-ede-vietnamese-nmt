# Nhật ký dùng AI

Ghi ngay trong ngày. Yau Award (quy định 2026) đòi: tên và phiên bản công cụ, giai đoạn, mục đích, thời điểm, tần suất,
lịch sử chat đính kèm, và người hướng dẫn chấp thuận trước.

| Ngày | Công cụ | Giai đoạn | AI đã làm gì | Bạn đã kiểm gì | Bằng chứng |
|---|---|---|---|---|---|
| Trước 11/2026 | Gemini 1.5 Flash; ChatGPT-4o; Claude 3.5 | v0 (PIISE) | Gemini sinh phía tiếng Việt của kho 408 cặp; hai công cụ kia hỗ trợ code và cấu trúc báo cáo (theo README v0) | ____ | ____ |
| 24/12/2026 | Claude Opus 5.6 (Claude Code) | Nâng cấp repo | Xem chi tiết bên dưới | **chưa** | Xuất lịch sử chat của phiên này và lưu lại |
| 24/12/2026 (phiên 2) | Claude Opus 5.6 (Claude Code) | Chuẩn bị pilot NLLB | Xem mục phiên 2 bên dưới | **chưa** | Xuất lịch sử chat của phiên này và lưu lại |

## Chi tiết ngày 24/12/2026

**Ý tưởng do AI đề xuất** (phải khai nếu dùng): chuyển trọng tâm sang đo rò rỉ train/test; đồ thị gần-trùng; công thức
tỉ lệ nhiễm kỳ vọng; cách chia theo thành phần liên thông; thí nghiệm bắt cặp "liều rò rỉ"; ngưỡng đổi hạng; các câu
hỏi gợi ý trong bản đánh giá thi cử (`docs/YAU_2027.md`, không đưa lên git).

**Code do AI viết:** `src/fetch_nirvlab.py`, `leakage.py`, `strata.py`, `baselines.py`, `stats.py`, `audit_corpus.py`,
`leak_experiment.py`, `run_arms.py`, `plot_leak.py`; `tests/test_leakage.py`, `tests/test_train_smoke.py`; `configs/leak.yaml`.
**Code do AI sửa:** `src/utils.py`, `train.py`, `eval_mt.py`, `align_sentences.py`; notebook Colab; `requirements.txt`.

**Thí nghiệm do AI chạy:** mọi con số trong mục 24/12/2026 của `docs/RESEARCH_LOG.md`.

**Tài liệu do AI soạn:** `README.md` và các file trong `docs/` có ngày 24/12/2026.

**AI không làm:** chứng minh toán, `docs/PREREG.md` (để trống), đề cương, báo cáo, thư gửi người hướng dẫn.

## Chi tiết ngày 24/12/2026, phiên 2

**Ý tưởng do AI đề xuất** (phải khai nếu dùng): thiết kế bắt chéo hai mô hình cho pilot; giữ lại một nửa số cụm test cho lần
chạy chính thức; phát hiện các seed dùng chung 387 cụm.

**Code do AI viết:** `src/pilot.py`, `tests/test_pilot.py`, `notebooks/pilot_colab.ipynb`. **Code do AI sửa:**
`src/leak_experiment.py` (thêm `--test-from`), `notebooks/colab_runner.ipynb` (mục 7 chỉ lấy test trong phần để dành).

**Sau khi bạn chạy thử trên Colab:** AI đọc log, viết `src/resume.py` và `configs/pilot.yaml`, sửa `src/train.py`, `src/pilot.py`,
`tests/test_pilot.py` và sổ Colab; AI cũng chọn cấu hình huấn luyện của pilot (xem `docs/RESEARCH_LOG.md`).

**Thí nghiệm do AI chạy:** chạy lại hai script kiểm toán; hai mốc TM và bảng từ trên tập pilot.

**Ngày 25/12/2026 (làm qua đêm theo yêu cầu của bạn):** AI đề xuất và chạy thí nghiệm tách nguyên nhân đổi hạng
(`src/decompose_flip.py`); viết `src/analyze_pilot.py` và hai file test đi kèm; thêm định nghĩa nhiễm hai phía vào
`src/audit_corpus.py`; đính chính README và nhật ký. Bốn phiên AI chạy song song; ba phiên kia làm kho ngôn ngữ khác, tổng
quan tài liệu, luật thi và người hướng dẫn. Buổi sáng, AI viết `notebooks/pilot_kaggle_B.ipynb`, thêm `--only` vào `src/pilot.py` và cho
`src/fetch_nirvlab.py` tự chuyển sang API khi thiếu pyarrow.

**AI không làm:** chạy NLLB thật, `docs/PREREG.md`, bản tóm tắt hoặc thư gửi người hướng dẫn.
