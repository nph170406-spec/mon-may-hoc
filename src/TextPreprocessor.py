import re
from html import unescape

class TextPreprocessor:

    def __init__(self):
        self.stop_words = {
            "the", "is", "a", "an", "and",
            "or", "of", "to", "in", "for",
            "on", "with", "this", "that"
        }

    def clean_html(self, text):
        text = unescape(str(text))
        text = re.sub(r'<[^>]+>', ' ', text)
        return text

    def clean_text(self, text):
        text = self.clean_html(text)
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)

        words = text.split()

        words = [
            word for word in words
            if word not in self.stop_words
        ]

        return " ".join(words)

    def transform(self, texts):
        return [self.clean_text(text) for text in texts]
