"""Mô hình SVM tuyến tính tự cài đặt (không dùng scikit-learn)."""
import numpy as np


class LinearSVM:
    """SVM tuyến tính, huấn luyện bằng Gradient Descent.

    Hàm mất mát: lam/2 * ||w||^2 + trung bình max(0, 1 - y * (X.w + b))^2
    (squared hinge loss)
    """

    def __init__(self, lam=2.5e-4, learning_rate=0.4, n_iters=1000):
        self.lam = lam                      # độ mạnh regularization
        self.learning_rate = learning_rate  # bước cập nhật
        self.n_iters = n_iters              # số vòng lặp
        self.w = None
        self.b = 0.0
        self.losses = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_signed = np.where(y == 1, 1.0, -1.0)  # SVM dùng nhãn -1 và +1
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.losses = []

        for _ in range(self.n_iters):
            # margin > 0: email nằm sai phía hoặc còn ở trong lề
            margin = np.maximum(0, 1 - y_signed * self.decision_function(X))
            self.losses.append(
                0.5 * self.lam * self.w.dot(self.w) + np.mean(margin ** 2))

            # Đạo hàm của hàm mất mát theo w và b
            error = -2 * y_signed * margin / n_samples
            grad_w = self.lam * self.w + X.T.dot(error)
            grad_b = error.sum()

            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b
        return self

    def decision_function(self, X):
        """f(x) = X.w + b"""
        return X.dot(self.w) + self.b

    def predict(self, X):
        """1 = Spam, 0 = Not Spam"""
        return (self.decision_function(X) >= 0).astype(int)
