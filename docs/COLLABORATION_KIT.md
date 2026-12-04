# Bộ công cụ liên hệ và làm việc với người bản ngữ

> Các mẫu dưới đây là điểm khởi đầu. Hãy sửa cho đúng giọng của bạn và nhờ thầy cô/phụ huynh xem trước
> khi gửi hoặc khi thu thập dữ liệu từ người thật.

## 1. Mẫu email xin người hướng dẫn (giảng viên/nhà nghiên cứu NLP)

**Tiêu đề:** Học sinh lớp 11 PTNK xin góp ý về dự án dịch máy Ê Đê–Việt

Kính gửi thầy/cô [Tên],

Em là [Tên], học sinh lớp 11 Toán, Trường PTNK, ĐHQG-HCM. Em và một bạn đang làm dự án dịch máy cho tiếng Ê Đê
(ngôn ngữ ít tài nguyên) bằng cách tinh chỉnh NLLB-200. Dự án đã vào vòng chung kết PIISE 2026.

Khi đọc lại kết quả, tụi em phát hiện đánh giá ban đầu chưa hợp lệ (rò rỉ dữ liệu, tham chiếu do LLM sinh) và đang làm lại:
chia tập theo bài báo, gióng hàng với bài tiếng Việt gốc, và nhờ người bản ngữ kiểm tra tập test.
Repo và nhật ký của tụi em ở đây: [link GitHub].

Em xin phép được nhờ thầy/cô góp ý 20–30 phút (online cũng được) về hai điểm: (1) thiết kế đánh giá và (2) hướng viết bài.
Nếu thầy/cô không có thời gian, em rất biết ơn nếu thầy/cô giới thiệu giúp một người phù hợp.

Em cảm ơn thầy/cô nhiều.
[Tên, lớp, trường, email]

## 2. Mẫu tin nhắn gửi người nói tiếng Ê Đê (giáo viên, sinh viên, cán bộ phát thanh)

Chào anh/chị [Tên], em là [Tên], học sinh PTNK TP.HCM. Tụi em làm một dự án nghiên cứu giúp máy dịch tiếng Ê Đê–Việt
để hỗ trợ việc học và bảo tồn tiếng Ê Đê. Em muốn nhờ anh/chị giúp kiểm tra và dịch khoảng [30–50] câu mỗi lần
(mỗi lần khoảng [30–45] phút), có thù lao [mức hợp lý] và ghi nhận đóng góp (nếu anh/chị đồng ý).
Anh/chị có thể cho em xin 15 phút để trình bày rõ hơn không ạ?

## 3. Mẫu đồng ý tham gia (rút gọn, chỉnh theo yêu cầu của trường/cuộc thi)
- Mục đích: nghiên cứu khoa học học sinh về dịch máy Ê Đê–Việt; không dùng thương mại.
- Việc người tham gia làm: dịch/kiểm tra/chấm các câu; thời gian dự kiến; thù lao.
- Quyền: dừng bất cứ lúc nào, không cần giải thích; có thể yêu cầu xóa dữ liệu của mình.
- Dữ liệu: bản dịch được dùng để huấn luyện/đánh giá và có thể công bố **không kèm tên** (trừ khi bạn đồng ý ghi nhận tên).
- Liên hệ: [email của nhóm và của người hướng dẫn]
- Chữ ký / ngày (hoặc ghi nhận đồng ý bằng văn bản).
Nếu tham gia cuộc thi quốc tế (vd. ISEF), quy định thường yêu cầu duyệt đạo đức **trước** khi thu thập dữ liệu từ người;
hãy kiểm tra quy định hiện hành sớm.

## 4. Hướng dẫn cho người dịch / kiểm tra câu
1. Dịch **nghĩa**, không dịch từng từ. Giữ nguyên số và tên riêng.
2. Dùng chính tả Ê Đê theo [chuẩn bạn thống nhất, ghi rõ]; nếu câu có biến thể chính tả, ghi chú.
3. Nếu câu khó hiểu hoặc bị lỗi, đánh dấu `?` thay vì đoán.
4. Không dùng công cụ dịch tự động hay LLM để dịch giúp. Ghi rõ nếu có tham khảo từ điển.
5. Với câu đã có bản dịch gợi ý: chọn `ok` / `sửa` (viết bản đúng) / `bỏ` (câu không dùng được).

## 5. Thang chấm chất lượng (100–200 câu, ≥ 2 người chấm độc lập)
- **Độ đủ nghĩa** (1–5): 1 = sai hoàn toàn, 3 = đúng một nửa ý, 5 = đủ nghĩa.
- **Độ trôi chảy** (1–5): 1 = không đọc được, 5 = tự nhiên.
- Mỗi người chấm riêng, không biết câu nào do máy nào dịch (xáo trộn thứ tự, ẩn tên hệ thống). Sau đó tính độ đồng thuận giữa các người chấm.
