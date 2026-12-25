Câu 1: Supervised Learning là gì?

Supervised Learning (học có giám sát) là cách dạy máy bằng dữ liệu **đã có sẵn đáp án (nhãn)**. Mô hình học mối liên hệ giữa đặc trưng và nhãn, rồi dự đoán nhãn cho dữ liệu mới. Ở bài này, máy học từ các email đã gắn nhãn "spam" hoặc "not spam", nên đây là bài toán phân loại nhị phân.

Câu 2: Các đặc trưng của email được đề liệt kê (6 loại)

1) Word frequency: số lần xuất hiện của một số từ khóa
2) Character frequency: tần suất ký tự đặc biệt như dấu chấm than, dấu đô la
3) Sender information: địa chỉ email người gửi
4) Recipient information: địa chỉ email người nhận
5) Subject line: nội dung tiêu đề
6) Email body: nội dung thư

Câu 3: Thuật toán đề gợi ý

1) Logistic Regression: mô hình hóa xác suất email là spam
2) Support Vector Machines (SVM): tìm siêu phẳng tách hai lớp, hợp với dữ liệu nhiều chiều
3) Naive Bayes: dựa trên định lý Bayes, giả định các đặc trưng độc lập khi đã biết lớp

Câu 4: Workflow gồm 4 bước theo thứ tự

Bước 1, Data Preprocessing: bỏ stop words, dấu câu, thẻ HTML; chuyển văn bản thành số (ví dụ TF-IDF); chia tập train và test

Bước 2, Model Training: huấn luyện mô hình trên tập train

Bước 3, Model Evaluation: đánh giá trên tập test bằng accuracy, precision, recall, F1-score

Bước 4, Model Deployment: triển khai để phân loại email mới

Câu 5: Cách lấy dữ liệu và nguồn nên ưu tiên

Đề nêu 5 cách:

1) Public Datasets (UCI, SpamAssassin, Kaggle)
2) Web Scraping (kho lưu trữ email, tài khoản công khai khi được phép)
3) Email Generation Tools (sinh email spam giả lập)
4) Crowdsourcing (thuê người gắn nhãn trên Amazon Mechanical Turk)
5) Personal Data (email cá nhân, phải có sự đồng ý)

Đề không nói rõ nguồn nào ưu tiên. Mình đề xuất nhóm dùng **Public Datasets** vì miễn phí, có sẵn nhãn và không vướng quyền riêng tư.

Nguồn nhóm nên lấy là **Enron-Spam**, có 13.496 email spam và 16.545 email thường, đủ lớn để làm TF-IDF. Bản tải nhanh: https://huggingface.co/datasets/SetFit/enron_spam

Phương án dự phòng là **SpamAssassin**, nhỏ gọn hơn (1.897 spam, 4.150 email thường): https://spamassassin.apache.org/old/publiccorpus/

Lưu ý khi chọn:

1) Đề ghi Enron Email Dataset nằm trên UCI, nhưng theo mình biết thì không phải, và bộ Enron gốc không có nhãn spam. Nhóm nhớ lấy đúng bản **Enron-Spam**.
2) [Spambase của UCI](https://archive.ics.uci.edu/ml/datasets/spambase/) đã được đổi sẵn thành 57 đặc trưng số, không còn văn bản thô nên không làm được bước làm sạch và TF-IDF.
3) [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/) là tin nhắn SMS, không phải email.

Câu 6: 3 hướng cải thiện kết quả**

1) Feature Engineering: thử các cách kết hợp đặc trưng khác nhau
2) Hyperparameter Tuning: tinh chỉnh tham số như độ mạnh regularization, learning rate
3) Ensemble Methods: kết hợp nhiều mô hình (Random Forest, Boosting) để tổng quát hóa tốt hơn và giảm overfitting
