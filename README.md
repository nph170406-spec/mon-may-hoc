# Phân loại email Spam/Ham

Lab 1 xây dựng pipeline phân loại email Spam/Ham. Các mô hình và bước biến đổi đặc trưng được tự cài đặt thành class riêng, không dùng thư viện ML dựng sẵn. Được phép dùng pandas và NumPy cho xử lý dữ liệu/tính toán.

## Chạy pipeline

Chạy từ thư mục gốc repo:

```powershell
python -m src.pipeline
```

Kết quả so sánh và dự đoán được ghi vào `results/manual/`.

## Thứ tự notebook

1. `notebooks/01_kham_pha_du_lieu.ipynb` - khám phá và làm sạch dữ liệu.
2. `notebooks/02_tien_xu_ly_tfidf.ipynb` - TF-IDF, chia tập và chạy pipeline.
3. `notebooks/03_model_naive_bayes.ipynb` - Naive Bayes.
4. `notebooks/04_model_logistic_regression.ipynb` - Logistic Regression.
5. `notebooks/05_model_svm_va_so_sanh.ipynb` - Linear SVM.
6. `notebooks/06_cai_thien_mo_hinh.ipynb` - thử số vòng lặp khác và so sánh.

## Cấu trúc mã nguồn

- `src/text_pipeline.py`: làm sạch, chia stratified và TF-IDF sparse tự viết.
- `src/naive_bayes.py`, `src/logistic_regression.py`, `src/svm.py`: ba class mô hình.
- `src/metrics.py`: confusion counts, accuracy, precision, recall và F1.
- `src/pipeline.py`: phối hợp các bước và xuất kết quả.

Không dùng scikit-learn, SciPy, NLTK, joblib hoặc thư viện plotting. Chạy kiểm thử bằng `python -m unittest discover -s tests -v`.
