1. Supervised Learning còn gọi là học có giám sát, là một phương pháp học máy sử dụng dữ liệu đã có nhãn để huấn luyện mô hình.
Dữ liệu dùng để huấn luyện là những email đã được phân loại thành email rác  và email bình thường 
2. Các đặc trưng (Features) của email

Có 6 loại đặc trưng:

Word Frequency: Tần suất xuất hiện của các từ trong email.

Character Frequency: Tần suất xuất hiện của các ký tự như !, $.

Sender Information: Thông tin người gửi.

Recipient Information: Thông tin người nhận.

Subject Line: Tiêu đề email.

Email Body: Nội dung email.

Những đặc trưng này giúp máy nhận biết và phân biệt email rác với email bình thường.

3. Các thuật toán phân loại

Logistic Regression: Tính xác suất để dự đoán email có phải Spam hay không.

SVM: Tìm ranh giới để phân chia email thành hai nhóm Spam và Not Spam.

Naive Bayes: Dựa vào xác suất của các đặc trưng để phân loại email.

4. Quy trình làm việc (Workflow)

Gồm 4 bước theo thứ tự:

Bước 1 – Data Preprocessing: Làm sạch, xử lý và chuẩn bị dữ liệu.

Bước 2 – Model Training: Cho mô hình học từ dữ liệu đã chuẩn bị.

Bước 3 – Model Evaluation: Kiểm tra và đánh giá khả năng dự đoán của mô hình.

Bước 4 – Model Deployment: Đưa mô hình vào sử dụng để phân loại các email mới.

5. Các cách thu thập dữ liệu

Có 5 cách:

Public Datasets: Lấy dữ liệu có sẵn từ các nguồn công khai.

Web Scraping: Thu thập dữ liệu từ các trang web có cho phép.

Email Generation Tools: Sử dụng công cụ để tạo dữ liệu email.

Crowdsourcing: Nhờ nhiều người tham gia thu thập hoặc gắn nhãn dữ liệu.

Personal Data: Sử dụng dữ liệu email cá nhân khi được cho phép.

Theo mình, nhóm nên lấy dữ liệu từ Kaggle vì trên đó có nhiều bộ dữ liệu có sẵn, đã được gắn nhãn và dễ sử dụng với Python. Như vậy nhóm sẽ tiết kiệm được thời gian thu thập dữ liệu.

6. Các hướng cải thiện kết quả 

Có 3 hướng được đề bài gợi ý:

Feature Engineering: Tạo thêm hoặc lựa chọn các đặc trưng phù hợp để máy học tốt hơn.

Hyperparameter Tuning: Điều chỉnh các siêu tham số của mô hình để cải thiện kết quả.

Ensemble Methods: Kết hợp nhiều mô hình để tăng khả năng dự đoán.
