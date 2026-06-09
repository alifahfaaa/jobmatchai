import pandas as pd

# ==========================================
# GROUND TRUTH
# ==========================================

relevant_jobs = {
    "Machine Learning Engineer",
    "Senior Machine Learning Engineer",
    "Machine Learning Researcher",
    "Data Scientist",
    "AI Engineer",
    "Research Engineer",
    "Research Scientist",
    "Deep Learning Engineer"
}

# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(file_path, method_name):

    df = pd.read_csv(file_path)

    recommended = set(
        df["title"].head(10)
    )

    tp = len(
        recommended.intersection(
            relevant_jobs
        )
    )

    precision = tp / len(recommended)

    recall = tp / len(relevant_jobs)

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = (
            2 * precision * recall
        ) / (precision + recall)

    print("\n", method_name)
    print("-" * 30)

    print("Precision :", round(precision, 3))
    print("Recall    :", round(recall, 3))
    print("F1 Score  :", round(f1, 3))

# ==========================================
# RUN ALL
# ==========================================

evaluate(
    "data/content_result.csv",
    "Content Based"
)

evaluate(
    "data/knowledge_result.csv",
    "Knowledge Based"
)

evaluate(
    "data/hybrid_result.csv",
    "Hybrid"
)