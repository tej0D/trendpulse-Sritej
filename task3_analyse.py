"""
Task 3 — Analyse the Cleaned Data with NumPy and Pandas
---------------------------------------------------------
Reads the CSV produced by Task 2 and produces a series of statistical
analyses that answer concrete questions about Reddit trending posts.

Input  : cleaned_posts.csv   (output of Task 2)
Output : analysis_results.txt  (a plain-text report)
         (also prints all findings to the console)
"""

import pandas as pd   # high-level data wrangling and groupby operations
import numpy as np    # low-level numerical computations

INPUT  = "cleaned_posts.csv"
OUTPUT = "analysis_results.txt"

# We will collect all output lines and write them to a file at the end
report_lines = []


def log(line=""):
    """Print a line to the console and also store it for the report file."""
    print(line)
    report_lines.append(line)


# ── Load ─────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    """Load the cleaned CSV into a DataFrame."""
    df = pd.read_csv(filepath, encoding="utf-8")
    log(f"[+] Loaded {len(df)} rows from {filepath}")
    return df


# ── Analysis 1: Descriptive statistics ───────────────────────────────────────
def descriptive_stats(df):
    """
    Compute basic descriptive statistics for the three main numeric columns:
    score, num_comments, and upvote_ratio.

    NumPy is used here to show we can compute these from raw arrays,
    independently of Pandas' built-in describe().
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 1 — Descriptive Statistics")
    log("════════════════════════════════════════════════════")

    for col in ["score", "num_comments", "upvote_ratio"]:
        arr = df[col].to_numpy()   # convert to NumPy array for raw computation

        log(f"\n  {col.upper()}")
        log(f"    count  : {len(arr)}")
        log(f"    mean   : {np.mean(arr):.2f}")
        log(f"    median : {np.median(arr):.2f}")
        log(f"    std    : {np.std(arr, ddof=1):.2f}")   # ddof=1 = sample std dev
        log(f"    min    : {np.min(arr):.2f}")
        log(f"    max    : {np.max(arr):.2f}")
        log(f"    25th % : {np.percentile(arr, 25):.2f}")
        log(f"    75th % : {np.percentile(arr, 75):.2f}")


# ── Analysis 2: Top 10 posts by score ─────────────────────────────────────────
def top_posts(df, n=10):
    """
    Show the n highest-scoring posts.
    We sort by score descending and display the title and subreddit.
    """
    log("\n════════════════════════════════════════════════════")
    log(f"  ANALYSIS 2 — Top {n} Posts by Score")
    log("════════════════════════════════════════════════════")

    top = df.nlargest(n, "score")[["title", "subreddit", "score", "num_comments"]]
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        # Truncate long titles for readability
        title = row["title"][:70] + "…" if len(row["title"]) > 70 else row["title"]
        log(f"  {rank:2}. [{row['subreddit']}] {title}")
        log(f"      score={row['score']:,}  comments={row['num_comments']:,}")


# ── Analysis 3: Posts per subreddit ──────────────────────────────────────────
def subreddit_breakdown(df):
    """
    Count how many posts each subreddit contributed, then show the top 10.
    GroupBy + value_counts is a classic Pandas operation.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 3 — Post Count per Subreddit (top 10)")
    log("════════════════════════════════════════════════════")

    counts = df["subreddit"].value_counts().head(10)
    for sub, count in counts.items():
        bar = "█" * count   # simple ASCII bar chart for instant visual feel
        log(f"  {sub:<20} {count:3}  {bar}")


# ── Analysis 4: Average score per subreddit ───────────────────────────────────
def avg_score_per_subreddit(df):
    """
    For each subreddit that has at least 3 posts, compute the mean score.
    Subreddits with fewer posts are excluded to avoid misleading averages.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 4 — Average Score per Subreddit (min 3 posts)")
    log("════════════════════════════════════════════════════")

    # groupby + agg lets us compute multiple stats at once
    grouped = (
        df.groupby("subreddit")["score"]
        .agg(post_count="count", mean_score="mean", max_score="max")
    )

    # Keep only subreddits with enough data to be meaningful
    grouped = grouped[grouped["post_count"] >= 3].sort_values("mean_score", ascending=False)

    log(f"  {'Subreddit':<20} {'Posts':>5}  {'Mean Score':>10}  {'Max Score':>10}")
    log(f"  {'-'*20} {'-'*5}  {'-'*10}  {'-'*10}")
    for sub, row in grouped.iterrows():
        log(f"  {sub:<20} {int(row['post_count']):>5}  {row['mean_score']:>10,.0f}  {int(row['max_score']):>10,}")


# ── Analysis 5: Post type breakdown ──────────────────────────────────────────
def post_type_analysis(df):
    """
    Compare text posts (is_self=True) vs link posts on score and engagement.
    NumPy is used to compute means from the two filtered arrays separately.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 5 — Text Posts vs Link Posts")
    log("════════════════════════════════════════════════════")

    text_scores = df[df["post_type"] == "text"]["score"].to_numpy()
    link_scores = df[df["post_type"] == "link"]["score"].to_numpy()

    text_eng = df[df["post_type"] == "text"]["engagement"].to_numpy()
    link_eng = df[df["post_type"] == "link"]["engagement"].to_numpy()

    log(f"\n  {'Metric':<20} {'Text Posts':>12} {'Link Posts':>12}")
    log(f"  {'-'*20} {'-'*12} {'-'*12}")
    log(f"  {'Count':<20} {len(text_scores):>12} {len(link_scores):>12}")

    # Guard against empty arrays (if the dataset has only one post type)
    if len(text_scores) > 0 and len(link_scores) > 0:
        log(f"  {'Mean Score':<20} {np.mean(text_scores):>12,.1f} {np.mean(link_scores):>12,.1f}")
        log(f"  {'Median Score':<20} {np.median(text_scores):>12,.1f} {np.median(link_scores):>12,.1f}")
        log(f"  {'Mean Engagement':<20} {np.mean(text_eng):>12,.1f} {np.mean(link_eng):>12,.1f}")


# ── Analysis 6: Hourly posting pattern ───────────────────────────────────────
def hourly_pattern(df):
    """
    Group posts by the UTC hour they were submitted and compute the mean score.
    This reveals whether certain times of day produce higher-scoring posts.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 6 — Mean Score by UTC Hour of Posting")
    log("════════════════════════════════════════════════════")

    hourly = df.groupby("post_hour")["score"].mean().sort_index()

    # Find the peak hour using NumPy argmax on the values array
    best_hour = int(hourly.index[np.argmax(hourly.values)])
    log(f"\n  Peak engagement hour (UTC): {best_hour:02d}:00")
    log(f"\n  {'Hour':>5}  {'Mean Score':>10}  {'Bar'}")
    log(f"  {'-----':>5}  {'----------':>10}  {'---'}")

    max_score = hourly.max()
    for hour, mean_score in hourly.items():
        bar_len = int((mean_score / max_score) * 30)   # scale to 30 chars
        bar = "▓" * bar_len
        log(f"  {hour:>5}  {mean_score:>10,.0f}  {bar}")


# ── Analysis 7: Pearson correlation matrix ───────────────────────────────────
def correlation_analysis(df):
    """
    Compute a Pearson correlation matrix for the key numeric columns using NumPy.
    Values close to +1 or -1 indicate a strong linear relationship.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 7 — Pearson Correlation Matrix")
    log("════════════════════════════════════════════════════")

    cols  = ["score", "upvote_ratio", "num_comments", "title_length", "engagement"]
    data  = df[cols].to_numpy()          # shape: (n_rows, n_cols)
    corr  = np.corrcoef(data, rowvar=False)   # rowvar=False -> columns are variables

    # Pretty-print the matrix
    col_width = 14
    header = "".join(f"{c:>{col_width}}" for c in cols)
    log(f"\n  {'':20}{header}")
    for i, row_label in enumerate(cols):
        row_str = "".join(f"{corr[i, j]:>{col_width}.3f}" for j in range(len(cols)))
        log(f"  {row_label:<20}{row_str}")

    # Call out the strongest off-diagonal correlation for the reader
    np.fill_diagonal(corr, 0)   # zero out the self-correlations (always 1.0)
    flat_idx = np.argmax(np.abs(corr))
    r, c = divmod(flat_idx, len(cols))
    log(f"\n  Strongest correlation: {cols[r]} vs {cols[c]}  (r = {corr[r, c]:.3f})")


# ── Analysis 8: NSFW & stickied breakdown ─────────────────────────────────────
def flag_breakdown(df):
    """
    Quick count of how many posts carry the over_18 (NSFW) or stickied flags.
    """
    log("\n════════════════════════════════════════════════════")
    log("  ANALYSIS 8 — Special Flag Breakdown")
    log("════════════════════════════════════════════════════")

    nsfw_count    = df["over_18"].sum()
    stickied_count = df["stickied"].sum()
    total         = len(df)

    log(f"\n  NSFW posts    : {nsfw_count:3}  ({nsfw_count/total*100:.1f}%)")
    log(f"  Stickied posts: {stickied_count:3}  ({stickied_count/total*100:.1f}%)")


# ── Save report ───────────────────────────────────────────────────────────────
def save_report(filepath):
    """Write all accumulated log lines to a plain-text file."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n[+] Report written -> {filepath}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_csv(INPUT)

    descriptive_stats(df)
    top_posts(df, n=10)
    subreddit_breakdown(df)
    avg_score_per_subreddit(df)
    post_type_analysis(df)
    hourly_pattern(df)
    correlation_analysis(df)
    flag_breakdown(df)

    log("\n[+] All analyses complete.")
    save_report(OUTPUT)
