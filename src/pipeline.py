"""End-to-end spam classification using custom models and Python libraries only."""

import csv
import time
from pathlib import Path

from src.logistic_regression import LogisticRegression
from src.metrics import classification_metrics, print_metrics_table
from src.naive_bayes import MultinomialNaiveBayes
from src.svm import LinearSVM
from src.text_pipeline import prepare_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "spam.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "manual"


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    csv_path=DEFAULT_DATA,
    results_dir=DEFAULT_RESULTS,
    test_size=0.2,
    seed=42,
    logistic_iterations=60,
    svm_iterations=50,
):
    """Train and evaluate the three classifiers recommended in the project handout."""
    data = prepare_dataset(csv_path, test_size=test_size, seed=seed)
    model_specs = [
        ("Multinomial Naive Bayes", MultinomialNaiveBayes(alpha=1.0)),
        ("Logistic Regression", LogisticRegression(n_iterations=logistic_iterations)),
        ("Linear SVM", LinearSVM(n_iterations=svm_iterations)),
    ]

    metric_rows = []
    prediction_rows = []
    model_objects = {}
    for model_name, model in model_specs:
        start = time.perf_counter()
        model.fit(data["x_train"], data["y_train"])
        predictions = model.predict(data["x_test"])
        elapsed = time.perf_counter() - start

        metric_rows.append(
            {
                "model": model_name,
                **classification_metrics(data["y_test"], predictions),
                "training_and_prediction_seconds": round(elapsed, 4),
            }
        )
        model_objects[model_name] = model
        for row_index, actual, predicted in zip(
            data["test_indices"], data["y_test"], predictions
        ):
            prediction_rows.append(
                {
                    "model": model_name,
                    "source_row": row_index,
                    "actual": "spam" if actual else "ham",
                    "predicted": "spam" if predicted else "ham",
                }
            )

    results_dir = Path(results_dir)
    _write_csv(
        results_dir / "model_comparison.csv",
        [
            "model", "accuracy", "precision", "recall", "f1",
            "tn", "fp", "fn", "tp", "support",
            "training_and_prediction_seconds",
        ],
        metric_rows,
    )
    _write_csv(
        results_dir / "predictions.csv",
        ["model", "source_row", "actual", "predicted"],
        prediction_rows,
    )

    return {
        "data": data,
        "metrics": metric_rows,
        "models": model_objects,
        "results_dir": results_dir,
    }


def main():
    print("Spam email classification - custom ML pipeline")
    results = run_pipeline()
    data = results["data"]
    spam_count = sum(row["label"] for row in data["rows"])
    ham_count = len(data["rows"]) - spam_count
    print(f"Usable unique emails: {len(data['rows'])}")
    print(f"Train/test: {len(data['y_train'])}/{len(data['y_test'])}")
    print(f"Vocabulary fitted on training data: {len(data['vectorizer'].vocabulary)} terms")
    print(f"Class counts: ham={ham_count}, spam={spam_count}")
    print_metrics_table(results["metrics"])
    print(f"Saved results to: {results['results_dir']}")


if __name__ == "__main__":
    main()
