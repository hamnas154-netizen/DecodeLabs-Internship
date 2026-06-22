"""
Tech Stack Recommender
-----------------------
A content-based recommendation engine (Project 3: AI Recommendation Logic).

How it works (the IPO pipeline):
1. INGESTION  -> Take the user's skills as input.
2. SCORING    -> Convert skills + job-role data into TF-IDF vectors,
                 then calculate Cosine Similarity between the user's
                 profile and every job role.
3. SORTING    -> Rank job roles by similarity score (highest first).
4. FILTERING  -> Return only the Top-N most relevant matches.

Run it with:  python recommender.py
"""

import csv
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = "raw_skills.csv"
TOP_N = 3  # how many recommendations to show


def load_dataset(filepath):
    """Step 1 (partial): Read job roles and their skill sets from CSV."""
    roles = []
    skill_text = []
    try:
        with open(filepath, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                roles.append(row["job_role"])
                skill_text.append(row["skills"])
    except FileNotFoundError:
        print(f"Error: Could not find '{filepath}'. Make sure it's in the same folder.")
        sys.exit(1)

    if not roles:
        print(f"Error: '{filepath}' has no data rows.")
        sys.exit(1)

    return roles, skill_text


def get_user_skills():
    """Step 1: Ingestion — capture user state via direct input."""
    print("=" * 55)
    print("   TECH STACK RECOMMENDER — DecodeLabs Project 3")
    print("=" * 55)
    print("\nEnter at least 3 skills you have or want to use.")
    print("Example: Python, Cloud Computing, Automation\n")

    raw = input("Your skills (comma-separated): ").strip()
    skills = [s.strip() for s in raw.split(",") if s.strip()]

    while len(skills) < 3:
        print(f"\nPlease enter at least 3 skills (you entered {len(skills)}).")
        raw = input("Your skills (comma-separated): ").strip()
        skills = [s.strip() for s in raw.split(",") if s.strip()]

    return skills


def recommend(user_skills, roles, skill_text, top_n=TOP_N):
    """Steps 2-4: Vectorize, score with cosine similarity, sort, filter."""
    # The user's profile is just one more "document" in the same vocabulary
    # space as the job roles, joined into a single comma-separated string.
    user_profile = ", ".join(user_skills)
    corpus = skill_text + [user_profile]

    # Step 2: Scoring — TF-IDF weights generic vs. specific skills,
    # then cosine similarity measures the angle between vectors.
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    user_vector = tfidf_matrix[-1]       # last row = user profile
    item_vectors = tfidf_matrix[:-1]     # all rows except the last = job roles

    scores = cosine_similarity(user_vector, item_vectors).flatten()

    # Step 3: Sorting — rank by descending similarity score
    ranked = sorted(zip(roles, scores), key=lambda x: x[1], reverse=True)

    # Step 4: Filtering — truncate to Top-N
    return ranked[:top_n]


def display_results(results):
    print("\n" + "-" * 55)
    print(f"TOP {len(results)} RECOMMENDED CAREER PATHS")
    print("-" * 55)

    any_match = any(score > 0 for _, score in results)
    if not any_match:
        print("\nNo strong matches found in the current dataset.")
        print("Try different or more specific skills, or expand raw_skills.csv.")
        return

    for rank, (role, score) in enumerate(results, start=1):
        match_pct = round(score * 100, 1)
        print(f"{rank}. {role:<25} | Match: {match_pct}%")
    print()


def main():
    roles, skill_text = load_dataset(DATA_FILE)
    user_skills = get_user_skills()
    results = recommend(user_skills, roles, skill_text)
    display_results(results)


if __name__ == "__main__":
    main()