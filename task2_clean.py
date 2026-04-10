"""
Task 2 — Clean the Reddit Data with Pandas
-------------------------------------------
Reads the raw JSON produced by Task 1, applies a series of cleaning and
enrichment steps using Pandas, and writes a tidy CSV ready for analysis.

Input  : trending_posts.json   (output of Task 1)
Output : cleaned_posts.csv
"""

import json                    # to load the JSON envelope from Task 1
import pandas as pd            # core data-wrangling library
from datetime import datetime  # for converting Unix timestamps to readable dates

INPUT  = "trending_posts.json"
OUTPUT = "cleaned_posts.csv"


# ── Step 1: Load raw JSON ────────────────────────────────────────────────────
def load_json(filepath):
    """
    Open the JSON file written by Task 1 and return a Pandas DataFrame.
    The file has a metadata wrapper; the actual posts live under the 'posts' key.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        envelope = json.load(f)

    # Pull the list of post dicts and convert directly to a DataFrame
    df = pd.DataFrame(envelope["posts"])
    print(f"[+] Loaded {len(df)} rows from {filepath}")
    print(f"    Columns : {list(df.columns)}")
    return df


# ── Step 2: Drop exact duplicates ────────────────────────────────────────────
def drop_duplicates(df):
    """
    Remove any rows where every column value is identical.
    Reddit's API can occasionally return the same post twice at page boundaries.
    """
    before = len(df)
    df = df.drop_duplicates(subset="id", keep="first")   # 'id' is the unique post key
    removed = before - len(df)
    print(f"[+] Duplicates removed : {removed}  (rows remaining: {len(df)})")
    return df


# ── Step 3: Handle missing values ────────────────────────────────────────────
def handle_missing(df):
    """
    Fill or drop NaN values column by column with a sensible strategy:
      - Numeric columns  -> fill with 0 (a missing score/count means unknown, treat as 0)
      - Boolean columns  -> fill with False
      - String columns   -> fill with '[unknown]' so we can still group on them
    Rows where 'id' or 'title' is missing are dropped — they are unusable.
    """
    # Drop rows that are fundamentally broken (no id or no title)
    before = len(df)
    df = df.dropna(subset=["id", "title"])
    print(f"[+] Rows dropped (missing id/title): {before - len(df)}")

    # Numeric columns: replace NaN with 0
    numeric_cols = ["score", "num_comments", "upvote_ratio", "created_utc"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Boolean columns: replace NaN with False
    bool_cols = ["is_self", "over_18", "stickied"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].fillna(False)

    # String columns: replace NaN with a placeholder
    str_cols = ["subreddit", "author", "url"]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].fillna("[unknown]")

    print(f"[+] Missing values handled — remaining NaNs: {df.isnull().sum().sum()}")
    return df


# ── Step 4: Fix data types ────────────────────────────────────────────────────
def fix_dtypes(df):
    """
    Ensure every column has the correct Python/Pandas dtype.
    Reddit's JSON can mix ints and floats for score; we normalise everything.
    """
    df["score"]        = df["score"].astype(int)
    df["num_comments"] = df["num_comments"].astype(int)
    df["upvote_ratio"] = df["upvote_ratio"].astype(float)
    df["created_utc"]  = df["created_utc"].astype(float)

    # Boolean columns come through as Python bool or sometimes 0/1
    for col in ["is_self", "over_18", "stickied"]:
        df[col] = df[col].astype(bool)

    print("[+] Data types fixed")
    return df


# ── Step 5: Enrich with derived columns ──────────────────────────────────────
def add_derived_columns(df):
    """
    Create new columns that will be useful in Tasks 3 and 4.

    - created_dt    : human-readable UTC datetime string (from Unix timestamp)
    - post_hour     : hour of day (0-23) when the post was submitted
    - post_type     : 'text' for self-posts, 'link' for external links
    - engagement    : score + num_comments combined into one engagement signal
    - title_length  : number of characters in the post title
    """
    # Convert Unix timestamp to a readable datetime string
    df["created_dt"] = df["created_utc"].apply(
        lambda ts: datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    )

    # Extract the hour so we can later analyse posting-time patterns
    df["post_hour"] = df["created_utc"].apply(
        lambda ts: datetime.utcfromtimestamp(ts).hour
    )

    # Simple post type label — easier to read than a boolean flag
    df["post_type"] = df["is_self"].apply(lambda x: "text" if x else "link")

    # Engagement score: a rough combined popularity signal
    # (weights are arbitrary but consistent — good enough for relative comparison)
    df["engagement"] = df["score"] + df["num_comments"] * 2

    # Title length in characters — used in the correlation analysis in Task 3
    df["title_length"] = df["title"].str.len()

    print("[+] Derived columns added: created_dt, post_hour, post_type, engagement, title_length")
    return df


# ── Step 6: Remove outliers ───────────────────────────────────────────────────
def remove_outliers(df):
    """
    Drop rows where score is so extreme it is almost certainly a data error
    (e.g., a negative score or a suspiciously inflated one).
    We use the IQR (interquartile range) method:
      - Lower bound: Q1 - 3 * IQR  (lenient — trending posts can be huge)
      - Upper bound: Q3 + 3 * IQR
    Using 3x IQR (rather than the more common 1.5x) keeps viral posts intact.
    """
    q1  = df["score"].quantile(0.25)
    q3  = df["score"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 3 * iqr
    upper = q3 + 3 * iqr

    before = len(df)
    # Keep rows whose score falls within [lower, upper]
    df = df[(df["score"] >= lower) & (df["score"] <= upper)]
    print(f"[+] Outlier rows removed: {before - len(df)}  (score bounds: {lower:.0f} - {upper:.0f})")
    return df


# ── Step 7: Normalise text ────────────────────────────────────────────────────
def normalise_text(df):
    """
    Strip leading/trailing whitespace from string columns and ensure the
    subreddit name is consistently lower-cased (Reddit is case-insensitive).
    """
    df["title"]      = df["title"].str.strip()
    df["subreddit"]  = df["subreddit"].str.lower().str.strip()
    df["author"]     = df["author"].str.strip()
    print("[+] Text columns normalised (stripped, lower-cased where appropriate)")
    return df


# ── Step 8: Select and reorder final columns ─────────────────────────────────
def select_columns(df):
    """
    Keep only the columns that downstream tasks (3 & 4) actually need,
    and put them in a logical order.
    """
    final_cols = [
        "id", "title", "subreddit", "author",
        "score", "upvote_ratio", "num_comments",
        "created_dt", "post_hour", "post_type",
        "engagement", "title_length",
        "is_self", "over_18", "stickied", "url",
    ]
    # Only keep columns that exist (handles edge cases)
    final_cols = [c for c in final_cols if c in df.columns]
    df = df[final_cols]
    print(f"[+] Final column set ({len(final_cols)} columns): {final_cols}")
    return df


# ── Save ─────────────────────────────────────────────────────────────────────
def save_csv(df, filepath):
    """Write the cleaned DataFrame to CSV without the row index."""
    df.to_csv(filepath, index=False, encoding="utf-8")
    print(f"[+] Saved {len(df)} rows -> {filepath}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_json(INPUT)

    # Apply each cleaning step in order
    df = drop_duplicates(df)
    df = handle_missing(df)
    df = fix_dtypes(df)
    df = add_derived_columns(df)
    df = remove_outliers(df)
    df = normalise_text(df)
    df = select_columns(df)

    save_csv(df, OUTPUT)

    # Print a quick sanity-check summary
    print("\n── Preview (first 3 rows) ──────────────────────────────────────")
    print(df[["subreddit", "score", "num_comments", "post_type", "engagement"]].head(3).to_string())
    print(f"\n── Shape: {df.shape[0]} rows x {df.shape[1]} cols ──")
