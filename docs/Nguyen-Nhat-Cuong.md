1.Supervised Learning hay gọi là Học máy có giám sát là một phương pháp Machine Learning mà máy tính học từ dữ liệu đã có đáp án (nhãn) để dự đoán đáp án cho dữ liệu mới.
2.Trong ví dụ phân loại email Spam và Không Spam, Features (đặc trưng) là những thông tin máy tính sử dụng để nhận biết email có phải Spam hay không.

Một số đặc trưng thường gặp:
Feature (Đặc trưng)          Ví dụ
Người gửi (Sender)	         Địa chỉ email gửi đến
Tiêu đề (Subject)    	       Bạn đã trúng thưởng!
Nội dung (Content)	         Có từ "trúng thưởng", "miễn phí"
Số lượng liên kết (Links)    Email chứa 5 đường link
Từ khóa đáng ngờ	           Click ngay, Nhận quà
Tệp đính kèm (Attachments)	 Có file đính kèm hay không
Số lượng chữ in hoa	         NHẬN QUÀ NGAY
Phân biệt 3 khái niệm: 
- Features (X): Các đặc trưng của email.
- Label (y): Đáp án: Spam hoặc Không Spam.
- Model: Máy học cách dựa vào X để dự đoán y.
3.Với bài toán phân loại email Spam và Không Spam (Classification), những thuật toán thường được gợi ý có thể là:
1)Naive Bayes: Dựa vào xác suất xuất hiện của từ ngữ để dự đoán email Spam.
2) Decision Tree (Cây quyết định): Đưa ra quyết định dựa trên các điều kiện, ví dụ email có nhiều từ khóa đáng ngờ hay không.
3) K-Nearest Neighbors (KNN): So sánh email mới với những email tương tự đã có.
4) Logistic Regression: Tính xác suất email thuộc nhóm Spam hoặc Không Spam.
5) Support Vector Machine (SVM): Tìm ranh giới phân chia hai nhóm email.
Mẹo nhớ:
- Naive Bayes → Xác suất.
- Decision Tree → Cây điều kiện.
- KNN → Tìm hàng xóm giống nhau.
- Logistic Regression → Xác suất phân loại.
- SVM → Tìm ranh giới phân chia.
4.1. Xác định bài toán và kiểm tra dữ liệu 
   Xác định cần dự đoán gì, dữ liệu có những gì.
2. Data Splitting (Chia dữ liệu) 
   Chia dữ liệu thành Train / Validation / Test.
3. EDA (Khám phá dữ liệu)
   Tìm hiểu dữ liệu, phát hiện xu hướng, dữ liệu thiếu và bất thường.
4. Data Preprocessing & Feature Engineering
   Làm sạch, xử lý dữ liệu và tạo/chọn đặc trưng phù hợp.
5. Model Training & Evaluation
   Huấn luyện mô hình và đánh giá độ chính xác, hiệu quả.
  Ví dụ: Dự đoán email Spam
1. Xác định bài toán: Phân loại email Spam.
2. Chia dữ liệu: Train / Validation / Test.
3. EDA: Khám phá email, từ khóa, số lượng email Spam.
4. Preprocessing & Feature Engineering: Làm sạch nội dung, trích xuất đặc trưng.
5. Training & Evaluation: Huấn luyện mô hình và kiểm tra khả năng phân loại.


5.1. Các cách lấy dữ liệu phổ biến
-Cách lấy dữ liệu
+Dataset có sẵn --> Tải dữ liệu đã được thu thập --> Kaggle, UCI
+API --> Lấy dữ liệu từ dịch vụ cung cấp --> API của một nền tảng
+Web Scraping --> 	Thu thập dữ liệu từ website --> Trích xuất nội dung trang web
+Tự khảo sát/thu thập --> Tự tạo dữ liệu theo mục tiêu --> Thu thập email mẫu có sự đồng ý
+Database --> Truy vấn dữ liệu từ cơ sở dữ liệu --> MySQL, PostgreSQL

5.22. Nên ưu tiên nguồn nào?
1. UCI Machine Learning Repository: Dataset học thuật, phù hợp cho bài tập ML.
2. Kaggle: Nhiều dataset, dễ tải, thường có sẵn file CSV.
3. Hugging Face Datasets: Có nhiều bộ dữ liệu phục vụ NLP, xử lý văn bản.
4. Tự thu thập: Chỉ nên dùng khi dataset có sẵn không đáp ứng mục tiêu.

5.3
UCI – Spambase
Đề xuất số 1
datasciencespecialization.github.io
- 4.601 email mẫu.
- 57 đặc trưng (Features).
- Nhãn: Spam = 1, Không Spam = 0.
- Có sẵn dữ liệu dạng số, phù hợp thử các thuật toán Classification.
- Giấy phép CC BY 4.0, cho phép sử dụng và chỉnh sửa khi ghi nguồn. 
  archive.ics.uci.edu+1
  Link tải: [UCI Spambase Dataset](https://archive.ics.uci.edu/dataset/94/sms%2Bspam%2Bcollection?utm_source=chatgpt.com)
Lựa chọn số 2 – Spam Mails Dataset (Kaggle)
- Khoảng 5.171 email.
- Có nội dung email và nhãn Spam/Ham.
- Phù hợp nếu nhóm muốn tự xử lý văn bản, trích xuất Features rồi huấn luyện mô hình. 
  FAIR experiment+1 
  Link tải: [Kaggle – Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset?utm_source=chatgpt.com)

6
1. Feature Engineering (Kỹ thuật tạo đặc trưng)
Tạo thêm hoặc chọn lọc những đặc trưng có ích để mô hình nhận diện Spam tốt hơn.
Ví dụ:
- Số lượng từ đáng ngờ như FREE, WIN, MONEY.
- Số lượng đường link trong email.
- Tỷ lệ chữ in hoa.
- Số dấu chấm than trong email.
Mẹo nhớ: Làm cho dữ liệu đầu vào tốt hơn.
2. Model Tuning (Tinh chỉnh mô hình)
Thử điều chỉnh các tham số để tìm ra cấu hình hoạt động tốt hơn.
Ví dụ:
- Naive Bayes: thử các biến thể phù hợp.
- Decision Tree: điều chỉnh độ sâu cây (max_depth).
- KNN: điều chỉnh số hàng xóm (n_neighbors).
- SVM: điều chỉnh C và kernel.
Mẹo nhớ: Điều chỉnh cách máy học.
3. Thử nghiệm và so sánh nhiều thuật toán (Model Comparison)
Thử nhiều thuật toán trên cùng bộ dữ liệu rồi so sánh kết quả.

Ví dụ:
Naive Bayes	Nhanh, phù hợp phân loại văn bản
Decision Tree	Dễ giải thích
Logistic Regression	Đơn giản, dễ làm mô hình cơ bản
SVM	Có thể phân loại hiệu quả dữ liệu nhiều chiều
Dùng các chỉ số như:
- Accuracy: Độ chính xác tổng thể.
- Precision: Trong số email bị dự đoán là Spam, bao nhiêu email thực sự Spam?
- Recall: Trong số email Spam thực tế, mô hình tìm ra được bao nhiêu?
- F1-score: Cân bằng Precision và Recall.
