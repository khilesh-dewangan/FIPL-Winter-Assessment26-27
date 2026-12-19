
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent.parent
INDEX_FILE = ROOT / "data" / "knowledge_index.json"


class TicketRetriever:
    def __init__(self):
        with open(INDEX_FILE, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.texts = [doc["text"] for doc in self.documents]
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query, top_k=5):
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix)[0]

        ranked_indices = scores.argsort()[::-1]

        results = []
        for index in ranked_indices:
            if scores[index] <= 0:
                continue

            document = self.documents[index].copy()
            document["score"] = round(float(scores[index]), 4)
            results.append(document)

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    retriever = TicketRetriever()

    results = retriever.search(
        "Bill cannot post because the month is closed"
    )

    for item in results:
        print(item["id"], item["score"], item["text"][:150])
