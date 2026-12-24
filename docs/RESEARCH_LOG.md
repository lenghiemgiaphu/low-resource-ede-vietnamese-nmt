# Nhật ký nghiên cứu

## 24/12/2026 — Kiểm toán rò rỉ (thăm dò)

Người chạy: AI (Claude), chưa được bạn chạy lại. Lệnh: `audit_corpus.py`, `leak_experiment.py`. Metric: chrF++ mức câu, 0–100.
Khoảng tin cậy 95% lấy mẫu lại theo **cụm** câu giống nhau.

### 1. Tỉ lệ nhiễm [ĐÃ KIỂM CHỨNG bằng liệt kê vét cạn, mô phỏng và split thật]

| Ngưỡng τ | Ê Đê: công thức | Ê Đê: mô phỏng | Ê Đê: split công bố | K'Ho: công thức | K'Ho: mô phỏng |
|---|---|---|---|---|---|
| 1,0 | 14,7% | 14,8% | 14,0% | 12,7% | 12,8% |
| 0,7 | 22,1% | 22,1% | 21,9% | 15,1% | 15,2% |
| 0,5 | 40,2% | 40,3% | 38,7% | 20,7% | 20,8% |

- K'Ho: cách chia gốc không công bố, nên đây là giá trị *nếu* chia ngẫu nhiên. Không được nói ViKhoMT bị rò rỉ.
- Trùng nguyên văn nằm chủ yếu ở mục từ ngắn (40% số mục từ trong test). Ở câu Kinh Thánh chỉ 0,5%.
- Ở τ = 0,5 có một cụm 2.248 câu nối liền nhau, chủ yếu do câu ghép khuôn; 93% câu khuôn trong test bị nhiễm.

### 2. Thứ hạng trên split công bố

TM = chép bản dịch của câu train giống nhất. Bảng từ = IBM Model 1, dịch từng từ.

| Hiệu TM − bảng từ | Toàn tập | Chỉ câu sạch | Chỉ câu nhiễm |
|---|---|---|---|
| Ê Đê→Việt | +1,7 [−2,3; 6,4] | **−2,0 [−3,5; −0,4]**, p Holm = 0,026 | +7,6 [−2,0; 13,7] |
| Việt→Ê Đê | +0,4 [−2,6; 3,3] | **−3,5 [−5,0; −2,1]**, p Holm = 0,0015 | +6,5 [0,6; 9,7], p Holm = 0,078 |

Trên câu sạch, bảng từ hơn. Trên toàn tập, không kết luận được. CI theo cụm rộng gấp khoảng 5 lần CI theo câu (điểm TM Ê Đê→Việt:
22,8–38,9 so với 28,2–31,3), nên bootstrap theo câu trên kho này cho cảm giác chính xác giả.

### 3. Chia ngẫu nhiên so với chia sạch, 5 seed, cùng cỡ train

| Hiệu TM − bảng từ (trung bình ± sd qua seed) | Ngẫu nhiên | Sạch | Số seed đổi hạng |
|---|---|---|---|
| Ê Đê→Việt | +7,3 ± 0,5 | +0,5 ± 0,3 | 0/5 |
| Việt→Ê Đê | +2,6 ± 0,3 | −4,1 ± 0,5 | **5/5** |

### 4. Thí nghiệm bắt cặp: cùng tập test, cùng cỡ train

| Tăng điểm khi có một câu gần trùng trong train | TM | Bảng từ |
|---|---|---|
| Ê Đê→Việt | +24,6 [22,8; 26,4] | +0,5 [0,3; 0,7] |
| Việt→Ê Đê | +24,8 [22,9; 26,7] | +0,5 [0,3; 0,7] |

Điểm gần như tuyến tính theo tỉ lệ rò rỉ (lệch tối đa 0,53 điểm). Trên tập test cố định này TM không thua ở liều 0 (Việt→Ê Đê:
+1,1 [−0,6; 2,8]), nên thứ hạng **không** đổi. Kết luận đúng mực: rò rỉ thổi phồng TM rất mạnh; còn đổi hạng ở mục 3 là do cả rò
rỉ lẫn việc hai cách chia đưa loại câu khác nhau vào test.

### 5. Lỗi tìm được
- **[ĐÃ KIỂM CHỨNG]** Notebook v0 không đặt `tgt_lang`: nhãn mang thẻ của ngôn ngữ nguồn ở cả hai hướng. Kiểm trên transformers
  5.27.1; notebook v0 không ghi phiên bản đã dùng, nên chưa chắc lúc đó cũng bị.
- **[ĐÃ KIỂM CHỨNG]** `\w+` cắt đôi từ có `ơ̆ ư̆ ô̆ ê̆` (28% số câu NIRVLab). Đã sửa; split cũ không đổi.
- **[ĐÃ KIỂM CHỨNG]** `train.py` không chạy được với transformers 5 và khi bật label smoothing. Đã sửa, đã thử trọn vòng bằng mô hình tí hon.
- **[ĐÃ KIỂM CHỨNG]** BLEU của v0 đo trên 15 câu đầu của chính kho huấn luyện.

### 6. Chưa làm
- [CHƯA CHẠY THỬ] NLLB tinh chỉnh trên hai nhánh sạch/rò rỉ; LoRA.
- [CẦN XÁC MINH] Độ chính xác của nhãn nguồn: đọc tay 120 dòng.
- [CẦN XÁC MINH] Câu khuôn có vô nghĩa thật không: hỏi người bản ngữ.

### 7. NLLB-200-600M chưa tinh chỉnh (100 câu dev sạch, greedy, mã `ind_Latn`)

| | NLLB chưa tinh chỉnh | Chép đầu vào | TM | Bảng từ |
|---|---|---|---|---|
| Ê Đê→Việt: BLEU / chrF++ mức kho | 0,5 / 9,2 | 0,4 / 8,5 | 11,2 / 26,7 | 4,6 / 24,5 |
| Việt→Ê Đê: BLEU / chrF++ mức kho | 0,1 / 11,1 | 0,4 / 8,2 | 13,3 / 29,7 | 7,7 / 33,0 |

NLLB gốc gần như bằng việc chép nguyên đầu vào. Mọi thí nghiệm cần mô hình "biết sẵn" Ê Đê (như lượng tử hóa trong v3) sẽ gặp
hiệu ứng sàn nếu không tinh chỉnh trước. Mẫu chỉ 100 câu, nên chỉ dùng để định hướng.

## 24/12/2026 (phiên 2) — Chạy lại và chuẩn bị pilot NLLB

Người chạy: AI (Claude), trên một máy khác (Linux, Python 3.13). Bạn chưa chạy lại.

- **[ĐÃ KIỂM CHỨNG]** Chạy lại `leak_experiment.py` và `audit_corpus.py` từ dữ liệu gốc (SHA-256 khớp): mọi con số ở mục 1–4 cho
  bộ Ê Đê trùng với lần trước. Đây là kiểm tra tính tái lập của code, không phải bằng chứng độc lập. K'Ho và mục 7 chưa chạy lại.
- **[ĐÃ KIỂM CHỨNG] Hạn chế mới tìm ra:** ở τ = 0,5, cả kho chỉ có **387 cụm** có câu làm test được trong thí nghiệm bắt cặp. Vì vậy 5 seed
  ở mục 4 (và 3 seed trong `configs/leak.yaml`) đều dùng *cùng 387 cụm*, chỉ khác câu được chọn trong cụm và phần train. CI ở
  mục 4 đã lấy mẫu theo cụm (k = 387) nên không bị hẹp giả, nhưng không được gọi đó là 5 tập test độc lập.
- **Hệ quả:** nếu pilot chấm NLLB trên cả 387 cụm thì không còn câu Ê Đê nào "chưa xem" cho lần chạy có tiền đăng ký. `src/pilot.py` chia
  đôi: 194 cụm cho pilot, 193 cụm để dành (`results/pilot/reserved_ids.csv`). Hai mốc TM và bảng từ thì đã được xem trên cả 387 cụm.
- **Pilot:** thiết kế bắt chéo, hai mô hình, một seed. Phần chênh chất lượng đồng đều giữa hai mô hình triệt tiêu; chênh lệch không
  đồng đều giữa các câu thì không. Hai mốc trên đúng tập test pilot (mô hình "sạch" → "rò rỉ"):

| Hiệu ứng rò rỉ, chrF++ mức câu | TM | Bảng từ | NLLB tinh chỉnh |
|---|---|---|---|
| Ê Đê→Việt | +22,4 [19,9; 24,9] | +0,3 [0,0; 0,6] | [CHƯA CHẠY] |
| Việt→Ê Đê | +23,5 [20,7; 26,2] | +0,3 [0,1; 0,6] | [CHƯA CHẠY] |

- Đã chạy trọn quy trình pilot bằng mô hình tí hon trên CPU (kể cả chạy tiếp sau khi ngắt). **Chưa** chạy với NLLB thật trên GPU.

## Công trình liên quan

| Công trình | Liên quan thế nào | AI đã đọc | Bạn đã đọc |
|---|---|---|---|
| [TAME-MT](https://github.com/hunterschep/TAME-MT) (Scheppat) | **Gần nhất**: đo độ phơi nhiễm bằng n-gram ký tự, mốc TM. Phải so sánh trực tiếp | README | ☐ |
| [Kusaal MT, preprint](https://www.researchsquare.com/article/rs-11887406/v1) | Nói rõ câu Kinh Thánh gần trùng làm phồng điểm nhưng chưa đo | Trang bài | ☐ |
| [Elangovan và cs., EACL 2021](https://arxiv.org/abs/2102.01818) | Chồng lấn train/test làm phồng điểm NLP | Tóm tắt hoặc kết quả tìm kiếm | ☐ |
| [Søgaard và cs.](https://arxiv.org/abs/2005.00636) | Phê phán chia ngẫu nhiên | Tóm tắt hoặc kết quả tìm kiếm | ☐ |
| Gorman & Bedrick, ACL 2019 | Thứ hạng không bền khi đổi split | Chưa | ☐ |
| DataSAIL (Joeres và cs., Nature Communications 2025) | Chia tập giảm rò rỉ như bài toán tối ưu | Tóm tắt hoặc kết quả tìm kiếm | ☐ |
| [Lee và cs.](https://arxiv.org/abs/2107.06499) | Khử trùng lặp dữ liệu huấn luyện | Tóm tắt hoặc kết quả tìm kiếm | ☐ |
| [ViKhoMT, LREC 2026](https://aclanthology.org/2026.lrec-1.687/) | K'Ho–Việt; nhóm UIT, ĐHQG-HCM | Trang bài và repo | ☐ |

Chưa tuyên bố điều gì là "mới" hay "đầu tiên" cho đến khi cột cuối được đánh dấu hết.
