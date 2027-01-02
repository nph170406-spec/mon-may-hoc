"""Classification metrics implemented without a metrics library."""


def classification_metrics(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Actual and predicted labels must have equal non-zero lengths.")
    if any(label not in {0, 1} for label in actual + predicted):
        raise ValueError("Metrics expect binary labels encoded as 0 and 1.")

    true_negative = false_positive = false_negative = true_positive = 0
    for truth, guess in zip(actual, predicted):
        if truth == 0 and guess == 0:
            true_negative += 1
        elif truth == 0 and guess == 1:
            false_positive += 1
        elif truth == 1 and guess == 0:
            false_negative += 1
        else:
            true_positive += 1

    total = len(actual)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (true_positive + true_negative) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "support": total,
    }


def print_metrics_table(results):
    columns = ("model", "accuracy", "precision", "recall", "f1")
    widths = (27, 10, 10, 10, 10)
    print(" | ".join(name.ljust(width) for name, width in zip(columns, widths)))
    print("-+-".join("-" * width for width in widths))
    for result in results:
        values = [result["model"]]
        values.extend(f"{result[name]:.4f}" for name in columns[1:])
        print(" | ".join(value.ljust(width) for value, width in zip(values, widths)))
