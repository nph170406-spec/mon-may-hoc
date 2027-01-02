import random

class StratifiedSplitter:

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def split(self, X, y):

        random.seed(self.random_state)

        classes = {}

        for i, label in enumerate(y):
            classes.setdefault(label, []).append(i)

        train_indices = []
        test_indices = []

        for label, indices in classes.items():

            random.shuffle(indices)

            test_count = round(
                len(indices) * self.test_size
            )

            test_indices.extend(indices[:test_count])
            train_indices.extend(indices[test_count:])

        random.shuffle(train_indices)
        random.shuffle(test_indices)

        X_train = [X[i] for i in train_indices]
        X_test = [X[i] for i in test_indices]

        y_train = [y[i] for i in train_indices]
        y_test = [y[i] for i in test_indices]

        return X_train, X_test, y_train, y_test
