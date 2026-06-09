import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("data/jobmatch_clean.csv")

print("Dataset :", df.shape)

# ==========================================
# USER PROFILE
# ==========================================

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
Statistics
Feature Engineering
NLP
Computer Vision
Predictive Modeling
MLOps
"""

user_skills = {
    "python",
    "sql",
    "machine learning",
    "data science",
    "deep learning",
    "tensorflow",
    "pytorch"
}

preferred_location = "California"

# ==========================================
# EMBEDDING MODEL
# ==========================================

print("Loading model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ==========================================
# EMBEDDING JOBS
# ==========================================

job_embeddings = model.encode(
    df["content"].fillna("").tolist(),
    show_progress_bar=True
)

# ==========================================
# EMBEDDING USER
# ==========================================

user_embedding = model.encode(
    [user_profile]
)

# ==========================================
# SEMANTIC SIMILARITY
# ==========================================

semantic_scores = cosine_similarity(
    user_embedding,
    job_embeddings
).flatten()

df["semantic_score"] = semantic_scores

# ==========================================
# SKILL SCORE
# ==========================================

def skill_score(text):

    if pd.isna(text):
        return 0

    text = str(text).lower()

    matched = 0

    for skill in user_skills:
        if skill in text:
            matched += 1

    return matched / len(user_skills)

df["skill_score"] = (
    df["skill_name"]
    .apply(skill_score)
)

# ==========================================
# LOCATION SCORE
# ==========================================

df["location_score"] = (
    df["location"]
    .str.contains(
        preferred_location,
        case=False,
        na=False
    )
    .astype(int)
)

# ==========================================
# FINAL SCORE
# ==========================================

df["final_score"] = (
    0.80 * df["semantic_score"] +
    0.15 * df["skill_score"] +
    0.05 * df["location_score"]
)

# ==========================================
# SORT
# ==========================================

recommendations = df.sort_values(
    by="final_score",
    ascending=False
)

top10 = recommendations.head(10)

top10.to_csv(
    "data/hybrid_result.csv",
    index=False
)

print("\nTOP 10 RECOMMENDATION")
print(
    top10[
        [
            "title",
            "company_name",
            "location",
            "final_score"
        ]
    ]
)