1. Supervised Learning là gì?
Supervised Learning (học có giám sát) là phương pháp Machine Learning sử dụng dữ liệu đã được gắn nhãn để huấn luyện mô hình. Mô hình học từ dữ liệu mẫu để dự đoán và phân loại dữ liệu mới.
Trong bài toán này, mô hình học cách phân biệt:
Spam: Email rác.
Ham: Email bình thường.
2. Những loại đặc trưng (Features) của một email được đề bài liệt kê là những đặc trưng nào?
Các đặc trưng của email có thể bao gồm:
Nội dung email: Các từ khóa xuất hiện trong email.
Tiêu đề email: Nội dung tiêu đề.
Người gửi: Địa chỉ email người gửi.
Đường dẫn: Số lượng và đặc điểm liên kết trong email.
Đặc điểm ký tự: Số dấu chấm than, chữ in hoa, ký tự đặc biệt.
Độ dài email: Số từ hoặc số ký tự.
3. Đề bài gợi ý dùng những thuật toán phân loại nào?
Các thuật toán phân loại thường được đề xuất:
Naive Bayes.
Logistic Regression.
Decision Tree.
Random Forest.
Support Vector Machine (SVM).
4. Quy trình làm việc (Workflow) gồm mấy bước, theo thứ tự nào?
Gồm 6 bước:
Data Collection – Thu thập dữ liệu.
Data Preprocessing – Tiền xử lý dữ liệu.
Feature Extraction – Trích xuất đặc trưng.
Data Splitting – Chia dữ liệu huấn luyện và kiểm tra.
Model Training – Huấn luyện mô hình.
Model Evaluation – Đánh giá mô hình.
5. Đề bài chỉ ra những cách nào để lấy dữ liệu và nên ưu tiên nguồn nào?
Các nguồn có thể lấy dữ liệu:
UCI Machine Learning Repository.
Kaggle.
SpamAssassin Public Corpus.
Enron Email Dataset.
Đề xuất ưu tiên: SpamAssassin Public Corpus vì có dữ liệu email thực tế, bao gồm cả Spam và Ham, phù hợp với bài toán phân loại email.
6. Ngoài việc chạy xong một mô hình cơ bản, đề bài gợi ý 3 hướng nào để cải thiện kết quả?
Cải thiện dữ liệu và đặc trưng: Làm sạch dữ liệu, tối ưu cách trích xuất đặc trưng và sử dụng TF-IDF.
Tối ưu mô hình: Thử nghiệm nhiều thuật toán khác nhau và điều chỉnh tham số để tìm mô hình tốt hơn.
Cải thiện dữ liệu huấn luyện và đánh giá: Bổ sung dữ liệu, xử lý mất cân bằng dữ liệu và đánh giá bằng Precision, Recall, F1-score.
