import pandas as pd
import faiss

from sentence_transformers import SentenceTransformer

df = pd.read_csv("movies.csv")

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

index.add(
    embeddings
)


def semantic_search(query):

    query_embedding = model.encode(
        [query]
    )

    distances, indices = index.search(
        query_embedding,
        3
    )

    results = []

    for idx in indices[0]:
        results.append(
            df.iloc[idx]["title"]
        )

    return results

print(
    semantic_search(
        "surviving in space"
    )
)