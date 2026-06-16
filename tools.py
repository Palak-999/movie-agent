import pandas as pd
import faiss

from sentence_transformers import SentenceTransformer
from langchain_core.tools import tool

# Load dataset
df = pd.read_csv("movies.csv")

# -----------------------------
# FAISS + Embeddings Setup
# -----------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

texts = (
    df["title"] + " " +
    df["genre"] + " " +
    df["description"]
)

embeddings = model.encode(
    texts.tolist()
)

index = faiss.IndexFlatL2(
    embeddings.shape[1]
)

index.add(embeddings)

# -----------------------------
# Genre Search
# -----------------------------

@tool
def search_by_genre(genre: str):
    """
    Search movies by genre.
    Examples:
    action, romance, sci-fi, drama
    """

    genre_map = {
        "romantic": "Romance",
        "romance": "Romance",
        "love": "Romance",
        "sci fi": "Sci-Fi",
        "science fiction": "Sci-Fi",
        "action": "Action",
        "drama": "Drama",
        "musical": "Musical"
    }

    genre = genre_map.get(
        genre.lower(),
        genre
    )

    result = df[
        df["genre"].str.lower()
        == genre.lower()
    ]

    if result.empty:
        return "No movies found"

    return result["title"].tolist()

# -----------------------------
# Search Movie
# -----------------------------

@tool
def search_movie(movie_name: str):
    """
    Search movie by exact title.
    Use only when user asks about a specific movie.
    Examples:
    Interstellar
    Titanic
    John Wick
    """

    result = df[
        df["title"].str.contains(
            movie_name,
            case=False,
            na=False
        )
    ]

    if result.empty:
        return "Movie not found"

    return result.to_dict(
        orient="records"
    )

# -----------------------------
# Search By Year
# -----------------------------

@tool
def search_by_year(year: int):
    """
    Search movies by release year.
    Example:
    Show movies from 2014
    """

    result = df[
        df["year"] == year
    ]

    if result.empty:
        return "No movies found"

    return result["title"].tolist()

# -----------------------------
# Available Genres
# -----------------------------

@tool
def get_genres():
    """
    Return all available genres.
    """

    return df["genre"].unique().tolist()

# -----------------------------
# Similar Movies
# -----------------------------

@tool
def similar_movies(movie_name: str):
    """
    Recommend movies similar to a given movie.
    Example:
    Recommend movies like Interstellar
    """

    movie_map = {
        "interstellar": [
            "Arrival",
            "The Martian",
            "Inception",
            "Avatar",
            "Gravity"
        ],
        "titanic": [
            "The Notebook",
            "La La Land"
        ],
        "john wick": [
            "Mad Max Fury Road",
            "The Dark Knight",
            "Iron Man"
        ]
    }

    return movie_map.get(
        movie_name.lower(),
        ["No similar movies found"]
    )

# -----------------------------
# Semantic Search Tool
# -----------------------------

@tool
def semantic_movie_search(query: str):
    """
    Find movies matching a theme.
    """

    query_embedding = model.encode(
        [query]
    )

    distances, indices = index.search(
        query_embedding,
        3
    )

    movies = []

    for idx in indices[0]:
        movies.append(
            df.iloc[idx]["title"]
        )

    return {
        "recommended_movies": movies
    }
# -----------------------------
# Tools List
# -----------------------------

TOOLS = [
    search_by_genre,
    search_movie,
    search_by_year,
    get_genres,
    similar_movies,
    semantic_movie_search
]