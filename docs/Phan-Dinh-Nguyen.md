- 1: supervised learning là dạng phương pháp mà mình sẽ đưa cho máy 1 tập dữ liệu đã gắn nhãn từ trước ví dụ email nào là spam hay email nào là not spam để nó học các cái đặt trưng của email đó và đưa ra quy luật từ đó thì khi gặp 1 email mới chưa gặp lần nào nó sẽ tự dự đoán được đúng cái nhãn mà nó đc học 
- 2: Những loại đặc trưng (features) của một email được đề bài liệt kê
Mỗi email được biểu diễn thành một vectơ gồm 6 loại đặc trưng sau:

Word frequency (Tần suất từ): Số lần một số từ khóa nhất định xuất hiện trong email.

Character frequency (Tần suất ký tự): Số lần xuất hiện của các ký tự đặc biệt (ví dụ: !, $).

Sender information (Thông tin người gửi): Địa chỉ email người gửi.

Recipient information (Thông tin người nhận): Địa chỉ email người nhận.

Subject line (Dòng tiêu đề): Nội dung văn bản ở tiêu đề email.

Email body (Nội dung email): Phần nội dung chính của email.
- 3: Đề bài gợi ý 3 thuật toán thuộc nhóm Classification Approach:

Logistic Regression (Hồi quy logistic): Mô hình hóa xác suất email là spam bằng hàm logistic, rất phổ biến cho phân loại nhị phân.

Support Vector Machines (SVM): Tìm một siêu phẳng (hyperplane) để phân tách nhóm email spam và không phải spam, hiệu quả tốt với dữ liệu nhiều chiều.

Naive Bayes: Dựa trên định lý Bayes, giả định các đặc trưng độc lập với nhau khi đã biết lớp (đơn giản nhưng rất hiệu quả với văn bản).
- 4: Quy trình làm việc (Workflow) Gồm 4 bước theo đúng thứ tự:

Data Preprocessing (Tiền xử lý dữ liệu): Làm sạch dữ liệu (bỏ từ dừng stop words, dấu câu, thẻ HTML) → chuyển văn bản thành số (ví dụ dùng TF-IDF) → chia tập Train/Test.

Model Training (Huấn luyện mô hình): Cho mô hình học trên tập huấn luyện (training set).

Model Evaluation (Đánh giá mô hình): Kiểm tra trên tập kiểm tra (testing set) bằng các chỉ số accuracy, precision, recall, F1-score.

Model Deployment (Triển khai mô hình): Đưa mô hình đã huấn luyện vào phân loại các email mới chưa từng thấy.
- 5: Đề bài nêu 5 cách thu thập dữ liệu:

Public Datasets (Tập dữ liệu công khai): UCI Machine Learning Repository (ví dụ bộ Enron Email Dataset), SpamAssassin, và Kaggle.

Web Scraping (Thu thập từ web): Từ các trang lưu trữ email (Google Groups, Yahoo Groups, mailing lists) hoặc tài khoản email công khai có cho phép.

Email Generation Tools: Dùng công cụ tự tạo email rác tổng hợp (synthetic spam).

Crowdsourcing: Thuê người gắn nhãn qua các nền tảng như Amazon Mechanical Turk.

Personal Data: Dùng email cá nhân (cần có sự đồng ý và tuân thủ quy định quyền riêng tư). 

 TUI ĐỀ XUẤT LẤY DỮ LIỆU TỪ KAGGLE NHA
- 6: Trong mục Additional Considerations, đề bài gợi ý 3 hướng:

Feature Engineering (Kỹ thuật tạo đặc trưng): Thử nghiệm các cách kết hợp đặc trưng khác nhau để mô hình học tốt hơn.

Hyperparameter Tuning (Tinh chỉnh siêu tham số): Tối ưu các tham số của mô hình (như regularization strength, learning rate).

Ensemble Methods (Phương pháp học kết hợp): Kết hợp nhiều mô hình với nhau (ví dụ: Random Forests, Boosting) để tăng khả năng tổng quát hóa và giảm hiện tượng quá khớp (overfitting).
 
