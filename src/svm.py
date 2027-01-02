"""Linear support vector machine trained with squared-hinge batch descent."""


class LinearSVM:
    """Binary linear SVM for sparse dictionary features, trained from scratch."""

    def __init__(
        self,
        learning_rate=0.5,
        n_iterations=50,
        regularization=0.001,
        class_weight="balanced",
    ):
        if learning_rate <= 0 or n_iterations < 1 or regularization < 0:
            raise ValueError("Invalid SVM hyperparameters.")
        if class_weight not in {"balanced", None}:
            raise ValueError("class_weight must be 'balanced' or None.")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.class_weight = class_weight
        self.weights = {}
        self.bias = 0.0
        self.loss_history = []

    def _score(self, vector):
        return self.bias + sum(
            self.weights.get(feature, 0.0) * value
            for feature, value in vector.items()
        )

    def fit(self, x_train, y_train):
        if len(x_train) != len(y_train) or not y_train:
            raise ValueError("Training features and labels must have equal non-zero lengths.")
        if any(label not in {0, 1} for label in y_train):
            raise ValueError("SVM labels must be 0 or 1.")

        features = set().union(*(vector.keys() for vector in x_train))
        label_counts = {label: y_train.count(label) for label in {0, 1}}
        if len(label_counts) != 2 or any(count == 0 for count in label_counts.values()):
            raise ValueError("Training data must contain both binary classes.")
        class_weights = {
            label: len(y_train) / (2 * label_counts[label])
            if self.class_weight == "balanced"
            else 1.0
            for label in label_counts
        }
        self.weights = {feature: 0.0 for feature in features}
        self.bias = 0.0
        self.loss_history = []
        sample_count = len(y_train)

        for iteration in range(self.n_iterations):
            gradients = {feature: 0.0 for feature in features}
            bias_gradient = 0.0
            hinge_loss = 0.0

            for vector, label in zip(x_train, y_train):
                signed_label = 1.0 if label == 1 else -1.0
                sample_weight = class_weights[label]
                margin = 1.0 - signed_label * self._score(vector)
                if margin > 0:
                    hinge_loss += sample_weight * margin * margin
                    error = -2.0 * signed_label * margin * sample_weight
                    bias_gradient += error
                    for feature, value in vector.items():
                        gradients[feature] += error * value

            rate = self.learning_rate / (1 + iteration / 30)
            for feature in features:
                gradient = gradients[feature] / sample_count
                gradient += self.regularization * self.weights[feature]
                self.weights[feature] -= rate * gradient
            self.bias -= rate * bias_gradient / sample_count

            penalty = 0.5 * self.regularization * sum(
                weight * weight for weight in self.weights.values()
            )
            self.loss_history.append(penalty + hinge_loss / sample_count)
        return self

    def decision_function(self, vector):
        if not self.weights:
            raise ValueError("Model must be fitted before prediction.")
        return self._score(vector)

    def predict(self, x_values):
        return [
            int(self.decision_function(vector) >= 0)
            for vector in x_values
        ]
