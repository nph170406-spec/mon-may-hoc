1. Supervised Learning là gì?
Supervised Learning (học có giám sát) là phương pháp học máy trong đó mô hình được huấn luyện bằng dữ liệu đã có nhãn (label). Mô hình học mối quan hệ giữa các đặc trưng đầu vào và nhãn đầu ra, sau đó sử dụng kiến thức đã học để dự đoán nhãn cho dữ liệu mới.

Trong bài toán phân loại email, hai nhãn thường dùng là:

• Spam: email rác, quảng cáo không mong muốn hoặc có dấu hiệu lừa đảo.
• Ham: email bình thường, hợp lệ.
Ví dụ: “Bạn đã trúng thưởng, nhận quà ngay!” có thể được gắn nhãn Spam; “Thông báo lịch học tuần sau” có thể được gắn nhãn Ham.

2. Các đặc trưng (Features) của một email
Feature là thông tin được trích xuất từ email để mô hình sử dụng khi phân loại. Các đặc trưng có thể gồm:

Nhóm đặc trưng

Ví dụ

Nội dung email

Từ khóa như free, winner, prize, discount; tần suất xuất hiện của từ.

Tiêu đề

Từ ngữ quảng cáo, khuyến mãi hoặc tiêu đề gây chú ý.

Người gửi

Địa chỉ email, tên miền người gửi.

Đường dẫn

Số lượng URL, tên miền lạ hoặc liên kết đáng ngờ.

Đặc điểm ký tự

Số dấu chấm than, tỷ lệ chữ in hoa, ký tự đặc biệt.

Độ dài

Số từ hoặc số ký tự trong email.

Tệp đính kèm

Có/không có tệp đính kèm, loại tệp.

Lưu ý: không phải bộ dữ liệu nào cũng có đầy đủ các trường trên. Với dữ liệu văn bản email, nhóm có thể bắt đầu bằng nội dung email và dùng TF-IDF để chuyển văn bản thành vector số.

3. Các thuật toán phân loại được đề xuất
Thuật toán

Đặc điểm

Naive Bayes

Nhanh, đơn giản, thường là lựa chọn baseline tốt cho phân loại văn bản.

Logistic Regression

Mô hình phân loại nhị phân phổ biến, dễ diễn giải và làm mốc so sánh.

Decision Tree

Đưa ra quyết định theo các điều kiện; dễ hình dung nhưng có thể quá khớp.

Random Forest

Kết hợp nhiều cây quyết định để cải thiện độ ổn định.

Support Vector Machine (SVM)

Thường hoạt động tốt với dữ liệu văn bản có nhiều chiều.

Đề xuất: bắt đầu với Multinomial Naive Bayes, sau đó so sánh với Logistic Regression và Linear SVM.

4. Quy trình làm việc (Workflow)
1. Thu thập dữ liệu (Data Collection): Tải email đã được gắn nhãn Spam/Ham từ nguồn dữ liệu công khai.

2. Tiền xử lý dữ liệu (Data Preprocessing): Làm sạch văn bản, chuẩn hóa, xử lý dữ liệu thiếu và loại bỏ nội dung không cần thiết.

3. Trích xuất đặc trưng (Feature Extraction): Chuyển văn bản thành số bằng Bag of Words hoặc TF-IDF.

4. Chia dữ liệu (Data Splitting): Chia tập train/test, ví dụ 80% huấn luyện và 20% kiểm tra; nên phân tầng theo nhãn (stratify).

5. Huấn luyện mô hình (Model Training): Huấn luyện thuật toán đã chọn trên tập train.

6. Đánh giá mô hình (Model Evaluation): Đánh giá bằng Precision, Recall, F1-score, Accuracy và Confusion Matrix.

5. Nguồn dữ liệu và đề xuất lựa chọn
Các nguồn có thể sử dụng:

• SpamAssassin Public Corpus: Bộ email công khai có cả Spam và Ham, phù hợp để thực hành xử lý email thực tế. https://spamassassin.apache.org/old/publiccorpus/
• UCI Spambase: Bộ dữ liệu đã trích xuất sẵn nhiều đặc trưng dạng số; thuận tiện để xây dựng mô hình phân loại cơ bản. https://archive.ics.uci.edu/dataset/94/spambase
• Kaggle: Có nhiều bộ dữ liệu email Spam/Ham do cộng đồng chia sẻ; cần kiểm tra nguồn gốc, giấy phép và chất lượng dữ liệu. https://www.kaggle.com/datasets
• Enron Email Dataset: Tập email thực tế, thường có thể dùng làm nguồn email bình thường (Ham); cần kết hợp nguồn Spam nếu xây dựng bài toán nhị phân. https://www.cs.cmu.edu/~enron/
Nguồn nên ưu tiên
Đề xuất ưu tiên SpamAssassin Public Corpus nếu nhóm muốn làm bài toán phân loại email dựa trên nội dung email thực tế, tự tiền xử lý và trích xuất TF-IDF. Nếu nhóm cần triển khai nhanh với dữ liệu đã chuyển thành các đặc trưng số, UCI Spambase là lựa chọn đơn giản hơn. Trước khi dùng, nhóm cần kiểm tra nhãn, số lượng mẫu, định dạng tệp và điều kiện sử dụng.

6. Ba hướng cải thiện kết quả mô hình
Hướng 1: Cải thiện dữ liệu và đặc trưng (Feature Engineering)
• Làm sạch văn bản nhất quán; xử lý HTML, URL và ký tự đặc biệt phù hợp.
• Thử TF-IDF, n-gram (unigram/bigram) và điều chỉnh giới hạn số lượng từ.
• Bổ sung đặc trưng như số URL, tỷ lệ chữ in hoa và số dấu câu nếu dữ liệu có các trường này.
Hướng 2: Tối ưu thuật toán và tham số (Model Tuning)
• So sánh Naive Bayes, Logistic Regression và Linear SVM trên cùng cách chia dữ liệu.
• Dùng Cross-validation và GridSearchCV/RandomizedSearchCV để tìm tham số phù hợp.
Hướng 3: Cải thiện dữ liệu huấn luyện và cách đánh giá
• Bổ sung dữ liệu đại diện, loại bỏ email trùng lặp và kiểm tra nhãn sai.
• Xử lý mất cân bằng lớp bằng class_weight hoặc kỹ thuật lấy mẫu khi cần.
• Theo dõi Precision, Recall, F1-score và Confusion Matrix; đặc biệt chú ý email Ham bị phân loại nhầm thành Spam.
