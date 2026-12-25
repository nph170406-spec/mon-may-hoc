1. Supervised Learning (Học máy có giám sát): Là phương pháp cho máy tính học từ dữ liệu đã được gắn nhãn trước, ví dụ email nào là Spam và email nào là Không Spam. Từ những dữ liệu này, máy sẽ học cách nhận biết các đặc điểm và tìm ra quy luật để dự đoán kết quả cho những email mới chưa từng gặp.
2. Features (Đặc trưng): Là những thông tin mà máy tính sử dụng để nhận biết một email có phải Spam hay không. Các đặc trưng bao gồm tần suất xuất hiện của từ khóa, số lần xuất hiện ký tự đặc biệt như !, $, thông tin người gửi, người nhận, tiêu đề và nội dung email. Ngoài ra, có thể xem xét số lượng đường link, từ ngữ đáng ngờ và tỷ lệ chữ in hoa.
Phân biệt 3 khái niệm chính:
Features (X): Những thông tin đặc trưng của email.
Label (y): Kết quả được gắn nhãn là Spam hoặc Không Spam.
Model: Mô hình học từ các đặc trưng để đưa ra dự đoán nhãn cho email.
3. Classification Approach (Phương pháp phân loại): Đây là phương pháp dùng để phân email thành các nhóm khác nhau. Với bài toán Spam và Không Spam, có thể sử dụng các thuật toán sau:
Naive Bayes: Dựa vào xác suất xuất hiện của từ ngữ và các đặc trưng để dự đoán email.
Decision Tree: Đưa ra quyết định thông qua các điều kiện được xây dựng thành dạng cây.
K-Nearest Neighbors (KNN): So sánh email mới với những email đã có để tìm nhóm tương tự.
Logistic Regression: Tính xác suất email thuộc nhóm Spam hoặc Không Spam.
Support Vector Machine (SVM): Tìm ranh giới phân chia hai nhóm email, phù hợp với dữ liệu có nhiều đặc trưng.
4. Workflow (Quy trình thực hiện): Quá trình xây dựng mô hình gồm các bước chính:
Xác định bài toán và khám phá dữ liệu (EDA): Xác định mục tiêu cần dự đoán, tìm hiểu dữ liệu và phát hiện những thông tin bất thường.
Data Preprocessing: Làm sạch dữ liệu, loại bỏ từ không cần thiết, dấu câu, thẻ HTML và chuyển nội dung văn bản thành dạng số bằng TF-IDF. Sau đó chia dữ liệu thành Train, Validation và Test.
Model Training: Sử dụng tập huấn luyện để máy tính học và xây dựng mô hình.
Model Evaluation: Đánh giá kết quả bằng các chỉ số Accuracy, Precision, Recall và F1-score.
Model Deployment: Đưa mô hình vào sử dụng để phân loại những email mới.
5. Data Collection (Thu thập dữ liệu): Có nhiều cách để thu thập dữ liệu phục vụ bài toán, phổ biến gồm:
Public Datasets: Sử dụng các bộ dữ liệu có sẵn từ UCI Machine Learning Repository, Kaggle hoặc SpamAssassin.Web Scraping: Thu thập nội dung email từ các trang web và nguồn dữ liệu công khai được phép sử dụng.
Email Generation Tools: Tạo email Spam giả lập để bổ sung dữ liệu huấn luyện.
Crowdsourcing: Nhờ nhiều người tham gia phân loại và gắn nhãn email.
Personal Data: Sử dụng email cá nhân khi có sự đồng ý và đảm bảo quyền riêng tư.
Ngoài ra, có thể lấy dữ liệu thông qua API, khảo sát hoặc truy vấn cơ sở dữ liệu như MySQL và PostgreSQL.
6. Additional Considerations (Các yếu tố cần cải thiện):
Feature Engineering: Tạo thêm hoặc lựa chọn những đặc trưng quan trọng như số lượng từ đáng ngờ, đường link, chữ in hoa và dấu chấm than để giúp mô hình nhận diện Spam tốt hơn.
Hyperparameter Tuning (Model Tuning): Điều chỉnh các tham số của thuật toán để tìm ra cấu hình phù hợp, ví dụ độ sâu của cây quyết định, số lượng hàng xóm của KNN hoặc tham số C của SVM.
Model Comparison: Thử nghiệm nhiều thuật toán trên cùng một bộ dữ liệu để so sánh hiệu quả. Có thể sử dụng Naive Bayes, Decision Tree, Logistic Regression và SVM.
Ensemble Methods: Kết hợp nhiều mô hình như Random Forest và Boosting nhằm cải thiện khả năng dự đoán và hạn chế hiện tượng quá khớp (Overfitting).
Các chỉ số đánh giá gồm Accuracy (độ chính xác tổng thể), Precision (độ chính xác khi dự đoán Spam), Recall (khả năng tìm ra email Spam thực tế) và F1-score (chỉ số cân bằng giữa Precision và Recall).
