Các class mô hình và pipeline phân loại email tự cài đặt:

- `text_pipeline.py`: làm sạch văn bản, chia stratified và TF-IDF sparse.
- `naive_bayes.py`: `MultinomialNaiveBayes`.
- `logistic_regression.py`: `LogisticRegression`.
- `svm.py`: `LinearSVM`.
- `metrics.py`: các chỉ số đánh giá.
- `pipeline.py`: train, so sánh và xuất dự đoán.

Không dùng thư viện ML dựng sẵn. Các mô hình được huấn luyện trực tiếp trong class `fit`.
