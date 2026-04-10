"""
Task 4 — Visualise the Data with Matplotlib
---------------------------------------------
Reads the cleaned CSV from Task 2 and produces 5 charts (+ 1 bonus chart)
that visually summarise the findings from Task 3.

All charts are saved as PNG files and also bundled into a single
multi-page PDF so you have one file to submit.

Input  : cleaned_posts.csv   (output of Task 2)
Outputs: chart1_score_distribution.png
         chart2_top_subreddits.png
         chart3_score_vs_comments.png
         chart4_hourly_scores.png
         chart5_post_type_comparison.png
         chart6_bonus_upvote_heatmap.png    ← bonus chart
         trendpulse_charts.pdf              ← all charts in one PDF
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec   # for the bonus multi-panel layout
from matplotlib.backends.backend_pdf import PdfPages   # multi-page PDF

INPUT  = "cleaned_posts.csv"
PDF_OUT = "trendpulse_charts.pdf"

# ── Shared style ──────────────────────────────────────────────────────────────
# Apply a clean, consistent look to every chart.
plt.rcParams.update({
    "figure.facecolor"  : "#0f1117",   # dark background (matches Reddit's dark mode)
    "axes.facecolor"    : "#1a1d27",
    "axes.edgecolor"    : "#3a3d4d",
    "axes.labelcolor"   : "#e0e0e0",
    "xtick.color"       : "#b0b0b0",
    "ytick.color"       : "#b0b0b0",
    "text.color"        : "#e0e0e0",
    "grid.color"        : "#2a2d3a",
    "grid.linestyle"    : "--",
    "grid.alpha"        : 0.5,
    "font.family"       : "DejaVu Sans",
    "font.size"         : 10,
})

ACCENT   = "#ff4500"    # Reddit's signature orange-red
ACCENT2  = "#7193ff"    # complementary blue
ACCENT3  = "#46d160"    # green for positive metrics


# ── Load ─────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding="utf-8")
    print(f"[+] Loaded {len(df)} rows from {filepath}")
    return df


# ── Chart 1: Score distribution (histogram + KDE overlay) ────────────────────
def chart1_score_distribution(df, pdf):
    """
    Histogram of post scores with a smooth KDE curve overlaid.
    Shows how scores are heavily right-skewed (most posts have modest scores,
    a few go viral with very high scores).
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    scores = df["score"].to_numpy()

    # Draw histogram with 20 bins; alpha so the KDE is visible on top
    ax.hist(scores, bins=20, color=ACCENT, alpha=0.6, edgecolor="white",
            linewidth=0.5, label="Post count per bin")

    # Compute a simple KDE manually with NumPy so we are not hiding the maths
    # Gaussian kernel: K(x) = (1/n) * sum_i  phi((x - x_i) / h)
    h       = 1.06 * np.std(scores) * len(scores) ** (-1/5)   # Silverman bandwidth
    x_range = np.linspace(scores.min(), scores.max(), 300)
    kde     = np.zeros_like(x_range)
    for xi in scores:
        kde += np.exp(-0.5 * ((x_range - xi) / h) ** 2)
    kde /= (len(scores) * h * np.sqrt(2 * np.pi))

    # Scale KDE to histogram counts (multiply density by bin width * n)
    bin_width = (scores.max() - scores.min()) / 20
    ax2 = ax.twinx()
    ax2.plot(x_range, kde, color=ACCENT2, linewidth=2.5, label="KDE density")
    ax2.set_ylabel("Density", color=ACCENT2)
    ax2.tick_params(axis="y", colors=ACCENT2)
    ax2.set_facecolor("none")

    ax.set_title("Chart 1 — Distribution of Post Scores", fontsize=14, pad=12, fontweight="bold")
    ax.set_xlabel("Score (upvotes − downvotes)")
    ax.set_ylabel("Number of Posts")
    ax.grid(True, axis="y")

    # Annotate median and mean
    ax.axvline(np.median(scores), color=ACCENT3, linestyle="--", linewidth=1.5,
               label=f"Median = {int(np.median(scores)):,}")
    ax.axvline(np.mean(scores), color="yellow", linestyle=":", linewidth=1.5,
               label=f"Mean = {int(np.mean(scores)):,}")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig("chart1_score_distribution.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart1_score_distribution.png")


# ── Chart 2: Top subreddits by mean score (horizontal bar) ───────────────────
def chart2_top_subreddits(df, pdf):
    """
    Horizontal bar chart of the top 10 subreddits ranked by mean post score.
    Bars are coloured by the number of posts (warmer = more posts).
    """
    # Filter to subreddits with at least 3 posts to avoid misleading averages
    grouped = (
        df.groupby("subreddit")["score"]
        .agg(mean_score="mean", post_count="count")
        .query("post_count >= 3")
        .sort_values("mean_score", ascending=True)   # ascending so top is at top
        .tail(10)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    # Use a colour map to encode post count on the bar colour
    norm   = plt.Normalize(grouped["post_count"].min(), grouped["post_count"].max())
    cmap   = plt.cm.YlOrRd
    colors = [cmap(norm(v)) for v in grouped["post_count"]]

    bars = ax.barh(grouped.index, grouped["mean_score"], color=colors, edgecolor="white",
                   linewidth=0.4, height=0.7)

    # Add value labels at the end of each bar
    for bar, val in zip(bars, grouped["mean_score"]):
        ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                f"{int(val):,}", va="center", fontsize=9, color="#e0e0e0")

    # Colour bar legend for post count
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label("Number of Posts", color="#e0e0e0")
    cbar.ax.yaxis.set_tick_params(color="#e0e0e0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#e0e0e0")

    ax.set_title("Chart 2 — Top 10 Subreddits by Mean Score", fontsize=14, pad=12, fontweight="bold")
    ax.set_xlabel("Mean Score")
    ax.grid(True, axis="x")

    fig.tight_layout()
    fig.savefig("chart2_top_subreddits.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart2_top_subreddits.png")


# ── Chart 3: Score vs Comments scatter (log scale) ────────────────────────────
def chart3_score_vs_comments(df, pdf):
    """
    Scatter plot of score vs num_comments.
    Both axes use a log scale because the distributions are heavily skewed.
    Points are coloured by upvote ratio to add a third dimension of information.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    scores   = df["score"].to_numpy()
    comments = df["num_comments"].to_numpy()
    ratios   = df["upvote_ratio"].to_numpy()

    sc = ax.scatter(scores, comments, c=ratios, cmap="coolwarm",
                    alpha=0.75, s=60, edgecolors="white", linewidths=0.3)

    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Upvote Ratio", color="#e0e0e0")
    cbar.ax.yaxis.set_tick_params(color="#e0e0e0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#e0e0e0")

    # Log scale handles the extreme outliers without compressing everything else
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Compute and display the Pearson r using NumPy
    r = np.corrcoef(np.log1p(scores), np.log1p(comments))[0, 1]
    ax.set_title(f"Chart 3 — Score vs Comments  (Pearson r = {r:.3f}, log scale)",
                 fontsize=13, pad=12, fontweight="bold")
    ax.set_xlabel("Score (log scale)")
    ax.set_ylabel("Number of Comments (log scale)")
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig("chart3_score_vs_comments.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart3_score_vs_comments.png")


# ── Chart 4: Hourly mean score (line + area) ─────────────────────────────────
def chart4_hourly_scores(df, pdf):
    """
    Line chart showing the mean post score grouped by the UTC hour of posting.
    A filled area below the line makes the peaks easy to spot.
    This reveals whether certain hours produce higher-scoring posts.
    """
    hourly = df.groupby("post_hour")["score"].mean().sort_index()

    fig, ax = plt.subplots(figsize=(11, 5))

    hours  = hourly.index.to_numpy()
    scores = hourly.values

    ax.plot(hours, scores, color=ACCENT, linewidth=2.5, marker="o",
            markersize=6, markerfacecolor="white", markeredgecolor=ACCENT, zorder=3)
    ax.fill_between(hours, scores, alpha=0.25, color=ACCENT)

    # Mark the peak hour with a vertical dashed line
    peak_hour = hours[np.argmax(scores)]
    ax.axvline(peak_hour, color=ACCENT3, linestyle="--", linewidth=1.5,
               label=f"Peak hour: {peak_hour:02d}:00 UTC")

    ax.set_title("Chart 4 — Mean Post Score by UTC Hour of Posting",
                 fontsize=14, pad=12, fontweight="bold")
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Mean Score")
    ax.set_xticks(range(0, 24))
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig("chart4_hourly_scores.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart4_hourly_scores.png")


# ── Chart 5: Post type comparison (grouped bar) ───────────────────────────────
def chart5_post_type_comparison(df, pdf):
    """
    Grouped bar chart comparing text posts vs link posts across four metrics:
    mean score, median score, mean comments, and mean engagement.
    Normalised so all four metrics share the same y-axis (percent of max).
    """
    text_df = df[df["post_type"] == "text"]
    link_df = df[df["post_type"] == "link"]

    metrics = ["Mean Score", "Median Score", "Mean Comments", "Mean Engagement"]

    # Compute raw values for each group
    text_vals = [
        text_df["score"].mean(),
        text_df["score"].median(),
        text_df["num_comments"].mean(),
        text_df["engagement"].mean(),
    ]
    link_vals = [
        link_df["score"].mean(),
        link_df["score"].median(),
        link_df["num_comments"].mean(),
        link_df["engagement"].mean(),
    ]

    # Normalise each metric to [0, 1] so they can be plotted on the same axis
    combined = np.array([text_vals, link_vals])
    col_max  = combined.max(axis=0)
    col_max[col_max == 0] = 1   # avoid division by zero
    text_norm = text_vals / col_max
    link_norm = link_vals / col_max

    x     = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width/2, text_norm, width, label=f"Text posts (n={len(text_df)})",
                color=ACCENT2, edgecolor="white", linewidth=0.4, alpha=0.85)
    b2 = ax.bar(x + width/2, link_norm, width, label=f"Link posts (n={len(link_df)})",
                color=ACCENT,  edgecolor="white", linewidth=0.4, alpha=0.85)

    # Add the raw values as annotations inside each bar
    def annotate_bars(bars, raw_vals):
        for bar, val in zip(bars, raw_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.06,
                    f"{val:,.0f}", ha="center", va="top", fontsize=8.5,
                    color="white", fontweight="bold")

    annotate_bars(b1, text_vals)
    annotate_bars(b2, link_vals)

    ax.set_title("Chart 5 — Text Posts vs Link Posts (normalised metrics)",
                 fontsize=14, pad=12, fontweight="bold")
    ax.set_ylabel("Normalised Value (1.0 = best in category)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(True, axis="y")

    fig.tight_layout()
    fig.savefig("chart5_post_type_comparison.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart5_post_type_comparison.png")


# ── Chart 6: BONUS — Subreddit × hour heatmap ─────────────────────────────────
def chart6_bonus_heatmap(df, pdf):
    """
    BONUS CHART — 2-D heatmap: subreddit (y-axis) vs UTC posting hour (x-axis).
    Cell colour = mean score for posts in that subreddit + hour bucket.
    Reveals which subreddits are most active (and highest scoring) at each hour.
    """
    # Pivot table: rows = subreddits with >= 3 posts, cols = hours 0-23
    top_subs = (
        df["subreddit"].value_counts()
        .head(10)
        .index
        .tolist()
    )

    pivot = (
        df[df["subreddit"].isin(top_subs)]
        .pivot_table(index="subreddit", columns="post_hour",
                     values="score", aggfunc="mean")
    )

    # Fill missing hour-subreddit combinations with 0
    pivot = pivot.reindex(columns=range(0, 24), fill_value=0)

    fig, ax = plt.subplots(figsize=(14, 6))

    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   interpolation="nearest")

    # Axis labels
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    # Colour bar
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("Mean Score", color="#e0e0e0")
    cbar.ax.yaxis.set_tick_params(color="#e0e0e0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#e0e0e0")

    ax.set_title("Chart 6 (Bonus) — Mean Score Heatmap: Subreddit × Posting Hour (UTC)",
                 fontsize=13, pad=12, fontweight="bold")
    ax.set_xlabel("UTC Hour of Day")
    ax.set_ylabel("Subreddit")

    fig.tight_layout()
    fig.savefig("chart6_bonus_upvote_heatmap.png", dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    print("[+] Saved chart6_bonus_upvote_heatmap.png")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_csv(INPUT)

    # Open a multi-page PDF so all charts are in one convenient file
    with PdfPages(PDF_OUT) as pdf:
        # Add metadata to the PDF
        d = pdf.infodict()
        d["Title"]   = "TrendPulse — Reddit Trending Posts Analysis"
        d["Author"]  = "TrendPulse Pipeline"
        d["Subject"] = "Visual analysis of Reddit trending post data"

        chart1_score_distribution(df, pdf)
        chart2_top_subreddits(df, pdf)
        chart3_score_vs_comments(df, pdf)
        chart4_hourly_scores(df, pdf)
        chart5_post_type_comparison(df, pdf)
        chart6_bonus_heatmap(df, pdf)      # bonus chart

    print(f"\n[+] All charts saved as individual PNGs and bundled into {PDF_OUT}")
    print("[+] Task 4 complete!")
