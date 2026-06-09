import pandas as pd

# ==========================================
# LOAD DATA
# ==========================================

postings = pd.read_csv("data/postings.csv")
skills = pd.read_csv("data/skills.csv")
job_skills = pd.read_csv("data/job_skills.csv")
companies = pd.read_csv("data/companies.csv")

print("Dataset loaded")

# ==========================================
# MERGE SKILLS
# ==========================================

job_skill_merge = pd.merge(
    job_skills,
    skills,
    on="skill_abr",
    how="left"
)

skill_group = (
    job_skill_merge
    .groupby("job_id")["skill_name"]
    .apply(lambda x: " ".join(x.astype(str)))
    .reset_index()
)

# ==========================================
# MERGE POSTINGS
# ==========================================

df = pd.merge(
    postings,
    skill_group,
    on="job_id",
    how="left"
)

# ==========================================
# MERGE COMPANIES
# ==========================================

company_info = companies[
    [
        "company_id",
        "name",
        "company_size",
        "state",
        "country",
        "city"
    ]
]

df = pd.merge(
    df,
    company_info,
    on="company_id",
    how="left"
)

# ==========================================
# HANDLE NULL
# ==========================================

text_cols = [
    "title",
    "description",
    "skill_name",
    "location",
    "formatted_work_type",
    "formatted_experience_level"
]

for col in text_cols:
    if col in df.columns:
        df[col] = df[col].fillna("")

# ==========================================
# CONTENT FEATURE
# ==========================================

df["content"] = (
    df["title"].astype(str) + " " +
    df["description"].astype(str) + " " +
    df["skill_name"].astype(str) + " " +
    df["formatted_work_type"].astype(str) + " " +
    df["formatted_experience_level"].astype(str)
)

# ==========================================
# SAVE
# ==========================================

selected = [
    "job_id",
    "title",
    "company_name",
    "location",
    "formatted_work_type",
    "formatted_experience_level",
    "skill_name",
    "content"
]

selected = [
    c for c in selected
    if c in df.columns
]

df[selected].to_csv(
    "data/jobmatch_clean.csv",
    index=False
)

print("Preprocessing selesai")