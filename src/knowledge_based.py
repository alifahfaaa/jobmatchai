import pandas as pd

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("data/jobmatch_clean.csv")

print("Dataset :", df.shape)

# ==========================================
# USER PREFERENCES
# ==========================================

preferred_location = "California"
preferred_work_type = "Full-time"

# ==========================================
# FILTER
# ==========================================

filtered = df.copy()

filtered = filtered[
    filtered["location"].str.contains(
        preferred_location,
        case=False,
        na=False
    )
]

filtered = filtered[
    filtered["formatted_work_type"].str.contains(
        preferred_work_type,
        case=False,
        na=False
    )
]

# ==========================================
# RANKING
# ==========================================

if "normalized_salary" in filtered.columns:

    filtered = filtered.sort_values(
        by="normalized_salary",
        ascending=False
    )

top10 = filtered.head(10)

top10.to_csv(
    "data/knowledge_result.csv",
    index=False
)

print(top10[
    [
        "title",
        "company_name",
        "location"
    ]
])