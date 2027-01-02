class Metrics:

    def accuracy(self, y_true, y_pred):

        correct = sum(
            a == b for a, b in zip(y_true, y_pred)
        )

        return correct / len(y_true)

    def precision(self, y_true, y_pred):

        tp = sum(
            a == 1 and b == 1
            for a, b in zip(y_true, y_pred)
        )

        fp = sum(
            a == 0 and b == 1
            for a, b in zip(y_true, y_pred)
        )

        return tp / (tp + fp) if tp + fp else 0

    def recall(self, y_true, y_pred):

        tp = sum(
            a == 1 and b == 1
            for a, b in zip(y_true, y_pred)
        )

        fn = sum(
            a == 1 and b == 0
            for a, b in zip(y_true, y_pred)
        )

        return tp / (tp + fn) if tp + fn else 0

    def f1_score(self, y_true, y_pred):

        p = self.precision(y_true, y_pred)
        r = self.recall(y_true, y_pred)

        return 2 * p * r / (p + r) if p + r else 0
