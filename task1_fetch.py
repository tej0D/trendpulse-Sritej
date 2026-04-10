"""
Task 1 — Fetch Trending Reddit Posts
-------------------------------------
Uses Reddit's public JSON API (no authentication needed) to pull the
top trending posts from r/popular, then saves them as raw JSON.

If the network is unavailable, a realistic sample dataset is generated
so the rest of the pipeline (Tasks 2-4) can still run.

Output : trending_posts.json
"""

import requests   # for HTTP requests to the Reddit API
import json       # for serialising / deserialising JSON
import time       # for UTC timestamps
import random     # used only when generating fallback sample data

# ── Config ──────────────────────────────────────────────────────────────────
SUBREDDIT = "popular"    # r/popular surfaces cross-subreddit trending posts
LISTING   = "hot"        # hot | new | top | rising
LIMIT     = 100          # Reddit allows a maximum of 100 posts per request
OUTPUT    = "trending_posts.json"

# Reddit rejects requests without a descriptive User-Agent (returns 429)
HEADERS = {
    "User-Agent": "TrendPulse/1.0 (data pipeline assignment; educational use)"
}

# ── Fetch from Reddit ────────────────────────────────────────────────────────
def fetch_posts(subreddit, listing, limit):
    """
    Call the public Reddit JSON endpoint and return a flat list of post dicts.

    Reddit's response is deeply nested:
      root -> data -> children -> [child.data, child.data, ...]
    We flatten each child.data into only the columns we need for Tasks 2-4.
    """
    url = f"https://www.reddit.com/r/{subreddit}/{listing}.json?limit={limit}"
    print(f"[*] Requesting: {url}")

    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()   # crash early on 4xx / 5xx errors

    raw      = response.json()
    children = raw["data"]["children"]   # list of post wrappers

    posts = []
    for child in children:
        post = child["data"]   # unwrap the actual post payload

        # Select and rename only the fields we will use downstream
        record = {
            "id"           : post.get("id"),
            "title"        : post.get("title"),
            "subreddit"    : post.get("subreddit"),
            "author"       : post.get("author"),
            "score"        : post.get("score"),           # upvotes - downvotes
            "upvote_ratio" : post.get("upvote_ratio"),    # fraction that upvoted
            "num_comments" : post.get("num_comments"),
            "created_utc"  : post.get("created_utc"),     # Unix timestamp (float)
            "url"          : post.get("url"),
            "is_self"      : post.get("is_self"),         # True = text/self post
            "over_18"      : post.get("over_18"),         # NSFW flag
            "stickied"     : post.get("stickied"),        # pinned by moderator
        }
        posts.append(record)

    return posts


# ── Fallback: generate realistic sample data ─────────────────────────────────
def generate_sample_posts(n=100):
    """
    Return n synthetic Reddit post dicts that mirror the real API schema.
    Used when the network is unavailable so Tasks 2-4 can still run locally.
    Scores, ratios, and comment counts are drawn from plausible distributions.
    """
    random.seed(42)   # fixed seed -> reproducible results

    # Subreddits that typically appear in r/popular
    subreddits = [
        "worldnews", "science", "technology", "AskReddit", "gaming",
        "movies", "music", "sports", "funny", "pics", "todayilearned",
        "news", "programming", "datascience", "MachineLearning",
    ]

    title_templates = [
        "Scientists discover new method to {verb} {noun}",
        "Breaking: {noun} announces major changes to {topic}",
        "Why {topic} is changing everything we know about {noun}",
        "TIL that {noun} was invented long before we thought",
        "After years of research, {noun} finally {verb}s {topic}",
        "The unexpected connection between {noun} and {topic}",
        "{topic} surpasses {noun} for the first time in history",
        "My thoughts on the current state of {topic} [long post]",
        "I spent 6 months studying {noun} — here is what I learned",
        "Most people do not know that {topic} can {verb} {noun}",
    ]

    verbs   = ["improve", "replace", "transform", "analyse", "predict", "control"]
    nouns   = ["AI", "climate", "DNA", "quantum computing", "the internet", "sleep"]
    topics  = ["machine learning", "energy", "medicine", "the economy", "education"]
    authors = ["user_" + str(i) for i in range(1, 40)]

    base_time = time.time() - 86400   # posts from roughly the last 24 hours

    posts = []
    for i in range(n):
        # Fill a template with random word choices
        tmpl  = random.choice(title_templates)
        title = (
            tmpl
            .replace("{verb}",  random.choice(verbs))
            .replace("{noun}",  random.choice(nouns))
            .replace("{topic}", random.choice(topics))
        )

        # Score: log-normal gives a realistic long-tail shape (a few viral posts)
        score = max(1, int(random.lognormvariate(7, 1.5)))

        # Upvote ratio is usually high for posts that reached the hot listing
        upvote_ratio = round(random.uniform(0.60, 0.99), 2)

        record = {
            "id"           : f"post_{i:04d}",
            "title"        : title,
            "subreddit"    : random.choice(subreddits),
            "author"       : random.choice(authors),
            "score"        : score,
            "upvote_ratio" : upvote_ratio,
            "num_comments" : random.randint(0, max(1, score // 10)),
            "created_utc"  : round(base_time - random.uniform(0, 86400), 1),
            "url"          : f"https://www.reddit.com/r/sample/comments/post_{i:04d}/",
            "is_self"      : random.random() < 0.4,   # ~40% are text posts
            "over_18"      : random.random() < 0.05,  # ~5% are NSFW
            "stickied"     : random.random() < 0.02,  # ~2% are pinned
        }
        posts.append(record)

    return posts


# ── Save ─────────────────────────────────────────────────────────────────────
def save_json(data, source_label, filepath):
    """
    Write the list of post dicts to a pretty-printed JSON file.
    A metadata wrapper records when the fetch happened and how many posts
    were retrieved, which is useful for auditing later pipeline steps.
    """
    envelope = {
        "fetched_at"  : time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source"      : source_label,
        "total_posts" : len(data),
        "posts"       : data,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(
            envelope,
            f,
            indent=2,           # human-readable indentation
            ensure_ascii=False  # preserve non-ASCII characters in titles
        )

    print(f"[+] Saved {len(data)} posts -> {filepath}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        # Attempt a live fetch from Reddit
        posts        = fetch_posts(SUBREDDIT, LISTING, LIMIT)
        source_label = f"r/{SUBREDDIT}/{LISTING} (live)"
        print(f"[+] Fetched {len(posts)} posts from Reddit")

    except Exception as e:
        # Network unavailable — fall back to generated data
        print(f"[!] Network error: {e}")
        print("[*] Falling back to generated sample data ...")
        posts        = generate_sample_posts(100)
        source_label = f"r/{SUBREDDIT}/{LISTING} (sample - network unavailable)"
        print(f"[+] Generated {len(posts)} sample posts")

    save_json(posts, source_label, OUTPUT)
