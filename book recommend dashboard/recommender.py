
import pickle
import pandas as pd
import os

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "SmartBook")


class BookRecommender:

    def __init__(self):

        # Load saved models
        with open(os.path.join(MODEL_DIR, "models\knn_model.pkl"), "rb") as f:
            self.knn_model = pickle.load(f)

        with open(os.path.join(MODEL_DIR, "tfidf_matrix.pkl"), "rb") as f:
            self.tfidf_matrix = pickle.load(f)

        with open(os.path.join(MODEL_DIR, "books.pkl"), "rb") as f:
            self.books = pickle.load(f)

        # Identify title column
        self.title_column = next(
            (col for col in self.books.columns
             if col.lower() == "title"),
            None
        )

        if self.title_column is None:
            raise ValueError("Books dataset must contain a Title column.")

        # Prepare title lookup
        self.books = self.books.reset_index(drop=True)

        if len(self.books) != self.tfidf_matrix.shape[0]:
            raise ValueError(
                "Books and TF-IDF matrix have different row counts."
            )

        self.title_lookup = (
            self.books[self.title_column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

    def recommend_books(self, book_title, n_recommendations=10):

        # Normalize user input
        search_title = book_title.strip().lower()

        # Find matching book
        matches = self.title_lookup[
            self.title_lookup == search_title
        ]

        if matches.empty:
            return {
                "error": f"Book '{book_title}' not found."
            }

        book_index = matches.index[0]

        # Find similar books
        distances, indices = self.knn_model.kneighbors(
            self.tfidf_matrix[book_index],
            n_neighbors=min(
                n_recommendations + 1,
                len(self.books)
            )
        )

        recommendations = []

        for distance, index in zip(distances[0], indices[0]):

            # Exclude searched book
            if index == book_index:
                continue

            book = self.books.iloc[index]

            recommendations.append({
                "title": str(book[self.title_column]),
                "similarity": round(1 - float(distance), 4)
            })

            if len(recommendations) == n_recommendations:
                break

        return recommendations
