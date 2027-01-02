import unittest

from src.logistic_regression import LogisticRegression
from src.metrics import classification_metrics
from src.naive_bayes import MultinomialNaiveBayes
from src.svm import LinearSVM
from src.text_pipeline import TfidfVectorizer, clean_text, stratified_split


class TextPipelineTests(unittest.TestCase):
    def test_clean_text_removes_html_punctuation_and_stop_words(self):
        self.assertEqual(clean_text("<b>FREE!</b> offer for YOU."), ["free", "offer"])

    def test_vectorizer_learns_vocabulary_from_fit_data_only(self):
        vectorizer = TfidfVectorizer()
        train_vectors = vectorizer.fit_transform(["ham useful"])
        test_vectors = vectorizer.transform(["spam unseen"])

        self.assertTrue(train_vectors[0])
        self.assertEqual(test_vectors, [{}])
        self.assertNotIn("unseen", vectorizer.vocabulary)

    def test_stratified_split_is_repeatable_and_keeps_both_labels(self):
        rows = [{"label": label} for label in [0] * 10 + [1] * 5]
        first = stratified_split(rows, test_size=0.2, seed=7)
        second = stratified_split(rows, test_size=0.2, seed=7)

        self.assertEqual(first, second)
        train_indices, test_indices = first
        self.assertEqual(len(train_indices) + len(test_indices), len(rows))
        self.assertEqual({rows[index]["label"] for index in test_indices}, {0, 1})


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x_train = [
            {0: 1.0, 1: 0.1},
            {0: 0.8, 1: 0.1},
            {1: 1.0, 0: 0.1},
            {1: 0.8, 0: 0.1},
        ]
        self.y_train = [0, 0, 1, 1]

    def test_each_custom_model_learns_simple_binary_example(self):
        models = [
            MultinomialNaiveBayes(),
            LogisticRegression(n_iterations=100),
            LinearSVM(n_iterations=100),
        ]
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.fit(self.x_train, self.y_train)
                self.assertEqual(model.predict(self.x_train), self.y_train)

    def test_metrics_compute_spam_precision_recall_and_f1(self):
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])

        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["tp"], 2)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 0.8)


if __name__ == "__main__":
    unittest.main()
