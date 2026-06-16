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

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(
    embeddings
)

print(
    "FAISS index created!"
)