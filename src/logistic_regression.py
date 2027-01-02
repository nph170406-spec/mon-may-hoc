"""Binary logistic regression trained by batch gradient descent, using Python only."""

import math


class LogisticRegression:
    """Binary classifier for sparse dictionary vectors with L2 regularization."""

    def __init__(self, learning_rate=0.8, n_iterations=60, l2=0.001, class_weight="balanced"):
        if learning_rate <= 0 or n_iterations < 1 or l2 < 0:
            raise ValueError("Invalid logistic regression hyperparameters.")
        if class_weight not in {"balanced", None}:
            raise ValueError("class_weight must be 'balanced' or None.")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l2 = l2
        self.class_weight = class_weight
        self.weights = {}
        self.bias = 0.0
        self.loss_history = []

    @staticmethod
    def _sigmoid(value):
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-min(value, 700)))
        exp_value = math.exp(max(value, -700))
        return exp_value / (1.0 + exp_value)

    def _score(self, vector):
        return self.bias + sum(
            self.weights.get(feature, 0.0) * value
            for feature, value in vector.items()
        )

    def fit(self, x_train, y_train):
        if len(x_train) != len(y_train) or not y_train:
            raise ValueError("Training features and labels must have equal non-zero lengths.")
        if any(label not in {0, 1} for label in y_train):
            raise ValueError("Logistic regression labels must be 0 or 1.")

        feature_indices = set().union(*(vector.keys() for vector in x_train))
        label_counts = {label: y_train.count(label) for label in {0, 1}}
        if len(label_counts) != 2 or any(count == 0 for count in label_counts.values()):
            raise ValueError("Training data must contain both binary classes.")
        class_weights = {
            label: len(y_train) / (2 * label_counts[label])
            if self.class_weight == "balanced"
            else 1.0
            for label in label_counts
        }
        self.weights = {feature: 0.0 for feature in feature_indices}
        self.bias = 0.0
        self.loss_history = []
        sample_count = len(y_train)

        for iteration in range(self.n_iterations):
            gradients = {feature: 0.0 for feature in feature_indices}
            bias_gradient = 0.0
            loss = 0.0

            for vector, label in zip(x_train, y_train):
                sample_weight = class_weights[label]
                probability = self._sigmoid(self._score(vector))
                error = (probability - label) * sample_weight
                probability = min(max(probability, 1e-15), 1 - 1e-15)
                loss -= sample_weight * (
                    label * math.log(probability)
                    + (1 - label) * math.log(1 - probability)
                )
                bias_gradient += error
                for feature, value in vector.items():
                    gradients[feature] += error * value

            step_size = self.learning_rate / math.sqrt(1 + iteration / 20)
            inverse_count = 1.0 / sample_count
            for feature in feature_indices:
                regularized_gradient = gradients[feature] * inverse_count + self.l2 * self.weights[feature]
                self.weights[feature] -= step_size * regularized_gradient
                loss += 0.5 * self.l2 * self.weights[feature] ** 2 * sample_count
            self.bias -= step_size * bias_gradient * inverse_count
            self.loss_history.append(loss * inverse_count)
        return self

    def predict_probability(self, vector):
        if not self.weights:
            raise ValueError("Model must be fitted before prediction.")
        return self._sigmoid(self._score(vector))

    def predict(self, x_values, threshold=0.5):
        return [
            int(self.predict_probability(vector) >= threshold)
            for vector in x_values
        ]
