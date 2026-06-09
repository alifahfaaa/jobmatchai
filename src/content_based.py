import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv(
    "data/jobmatch_clean.csv"
)

user_profile = """
Machine Learning Engineer
Python
SQL
Data Science
Artificial Intelligence
Deep Learning
TensorFlow
PyTorch
Scikit-Learn
NLP
Computer Vision
MLOps
"""

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

job_embeddings = model.encode(
    df["content"].fillna("").tolist(),
    show_progress_bar=True
)

user_embedding = model.encode(
    [user_profile]
)

scores = cosine_similarity(
    user_embedding,
    job_embeddings
).flatten()

df["score"] = scores

top10 = (
    df.sort_values(
        by="score",
        ascending=False
    )
    .head(10)
)

top10.to_csv(
    "data/content_result.csv",
    index=False
)

print(top10[
    [
        "title",
        "company_name",
        "score"
    ]
])