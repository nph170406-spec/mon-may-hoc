"""Text cleanup, stratified splitting, and sparse TF-IDF using Python only."""

import csv
import html
import math
import random
import re
from collections import Counter
from pathlib import Path


STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
HTML_TAG_PATTERN = re.compile(r"<[^>]*>")


def clean_text(value):
    """Decode HTML, lowercase, remove punctuation, and drop English stop words."""
    text = html.unescape(value or "")
    text = HTML_TAG_PATTERN.sub(" ", text).lower()
    tokens = TOKEN_PATTERN.findall(text)
    return [token for token in tokens if token not in STOP_WORDS]


def load_emails(csv_path):
    """Load labeled messages and remove empty or duplicate cleaned messages."""
    rows = []
    seen = set()
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"label", "text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain 'label' and 'text' columns.")

        for row_number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip().lower()
            if label not in {"ham", "spam"}:
                raise ValueError(f"Unexpected label on CSV row {row_number}: {label!r}")
            tokens = clean_text(row.get("text") or "")
            normalized_text = " ".join(tokens)
            if not normalized_text or normalized_text in seen:
                continue
            seen.add(normalized_text)
            rows.append(
                {
                    "text": normalized_text,
                    "label": 1 if label == "spam" else 0,
                    "label_name": label,
                }
            )
    if not rows:
        raise ValueError("No non-empty labeled email messages found.")
    return rows


def stratified_split(rows, test_size=0.2, seed=42):
    """Split row indices while preserving each class's approximate proportion."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    by_label = {}
    for index, row in enumerate(rows):
        by_label.setdefault(row["label"], []).append(index)

    rng = random.Random(seed)
    train_indices = []
    test_indices = []
    for label_indices in by_label.values():
        if len(label_indices) < 2:
            raise ValueError("Each class needs at least two rows for stratified split.")
        rng.shuffle(label_indices)
        test_count = min(len(label_indices) - 1, max(1, round(len(label_indices) * test_size)))
        test_indices.extend(label_indices[:test_count])
        train_indices.extend(label_indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


class TfidfVectorizer:
    """A sparse-dictionary TF-IDF vectorizer with smooth IDF and L2 normalization."""

    def __init__(self):
        self.vocabulary = {}
        self.idf = []

    def fit(self, documents):
        document_frequency = Counter()
        for document in documents:
            document_frequency.update(set(document.split()))

        terms = sorted(document_frequency)
        self.vocabulary = {term: index for index, term in enumerate(terms)}
        document_count = len(documents)
        self.idf = [
            math.log((1 + document_count) / (1 + document_frequency[term])) + 1
            for term in terms
        ]
        return self

    def transform(self, documents):
        if not self.vocabulary:
            raise ValueError("Vectorizer must be fitted before calling transform.")

        vectors = []
        for document in documents:
            counts = Counter(document.split())
            vector = {}
            for term, count in counts.items():
                index = self.vocabulary.get(term)
                if index is not None:
                    weight = (1 + math.log(count)) * self.idf[index]
                    vector[index] = weight
            norm = math.sqrt(sum(weight * weight for weight in vector.values()))
            if norm:
                vector = {index: weight / norm for index, weight in vector.items()}
            vectors.append(vector)
        return vectors

    def fit_transform(self, documents):
        return self.fit(documents).transform(documents)


def prepare_dataset(csv_path, test_size=0.2, seed=42):
    """Load, split, fit TF-IDF on training text only, and return sparse data."""
    rows = load_emails(csv_path)
    train_indices, test_indices = stratified_split(rows, test_size, seed)
    vectorizer = TfidfVectorizer()
    train_texts = [rows[index]["text"] for index in train_indices]
    test_texts = [rows[index]["text"] for index in test_indices]
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    y_train = [rows[index]["label"] for index in train_indices]
    y_test = [rows[index]["label"] for index in test_indices]
    return {
        "rows": rows,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "vectorizer": vectorizer,
    }
