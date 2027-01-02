"""Multinomial Naive Bayes implemented with Python standard-library types."""

import math
from collections import defaultdict


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes for non-negative sparse feature dictionaries."""

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = alpha
        self.classes = []
        self.log_prior = {}
        self.log_feature_probability = {}

    def fit(self, x_train, y_train):
        if len(x_train) != len(y_train) or not y_train:
            raise ValueError("Training features and labels must have equal non-zero lengths.")

        class_documents = defaultdict(int)
        feature_totals = defaultdict(float)
        feature_counts = defaultdict(lambda: defaultdict(float))
        vocabulary = set()

        for vector, label in zip(x_train, y_train):
            class_documents[label] += 1
            for feature, value in vector.items():
                if value < 0:
                    raise ValueError("Multinomial Naive Bayes requires non-negative features.")
                feature_counts[label][feature] += value
                feature_totals[label] += value
                vocabulary.add(feature)

        self.classes = sorted(class_documents)
        feature_count = max(1, len(vocabulary))
        document_count = len(y_train)
        self.log_prior = {
            label: math.log(class_documents[label] / document_count)
            for label in self.classes
        }
        self.log_feature_probability = {}
        for label in self.classes:
            denominator = feature_totals[label] + self.alpha * feature_count
            self.log_feature_probability[label] = {
                feature: math.log(
                    (feature_counts[label][feature] + self.alpha) / denominator
                )
                for feature in vocabulary
            }
        return self

    def predict_one(self, vector):
        if not self.classes:
            raise ValueError("Model must be fitted before prediction.")
        scores = {}
        for label in self.classes:
            score = self.log_prior[label]
            feature_log_probabilities = self.log_feature_probability[label]
            score += sum(
                value * feature_log_probabilities.get(feature, 0.0)
                for feature, value in vector.items()
            )
            scores[label] = score
        return max(self.classes, key=lambda label: scores[label])

    def predict(self, x_values):
        return [self.predict_one(vector) for vector in x_values]
