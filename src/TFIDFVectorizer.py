import math
from collections import Counter

class TFIDFVectorizer:

    def __init__(self):
        self.vocabulary = {}
        self.idf = {}

    def fit(self, documents):

        document_frequency = Counter()

        for document in documents:
            words = set(document.split())

            for word in words:
                document_frequency[word] += 1

        self.vocabulary = {
            word: index
            for index, word in enumerate(
                document_frequency.keys()
            )
        }

        total_documents = len(documents)

        for word, frequency in document_frequency.items():

            self.idf[word] = math.log(
                (1 + total_documents) /
                (1 + frequency)
            ) + 1

        return self

    def transform(self, documents):

        result = []

        for document in documents:

            words = document.split()
            counts = Counter(words)

            vector = {}

            total_words = len(words)

            if total_words == 0:
                result.append(vector)
                continue

            for word, count in counts.items():

                if word not in self.vocabulary:
                    continue

                tf = count / total_words

                weight = tf * self.idf[word]

                index = self.vocabulary[word]

                vector[index] = weight

            # Chuẩn hóa L2
            norm = math.sqrt(
                sum(value ** 2 for value in vector.values())
            )

            if norm > 0:
                vector = {
                    index: value / norm
                    for index, value in vector.items()
                }

            result.append(vector)

        return result

    def fit_transform(self, documents):
        self.fit(documents)
        return self.transform(documents)
