import pandas as pd

class Pipeline:

    def __init__(self):

        self.preprocessor = TextPreprocessor()
        self.splitter = StratifiedSplitter()
        self.vectorizer = TFIDFVectorizer()
        self.metrics = Metrics()

    def load_data(self, path):

        data = pd.read_csv(path, encoding="latin-1")

        data = data.iloc[:, :2]
        data.columns = ["label", "message"]

        data = data.dropna()
        data = data.drop_duplicates()

        data["label"] = data["label"].map({
            "ham": 0,
            "spam": 1
        })

        return data

    def run(self, path):

        data = self.load_data(path)

        X = self.preprocessor.transform(
            data["message"].tolist()
        )

        y = data["label"].tolist()

        X_train, X_test, y_train, y_test = (
            self.splitter.split(X, y)
        )

        self.vectorizer.fit(X_train)

        x_train = self.vectorizer.transform(X_train)
        x_test = self.vectorizer.transform(X_test)

        print("Số email:", len(X))
        print("Train:", len(x_train))
        print("Test:", len(x_test))

        print(
            "Vocabulary:",
            len(self.vectorizer.vocabulary)
        )

        return {
            "x_train": x_train,
            "x_test": x_test,
            "y_train": y_train,
            "y_test": y_test
        }
