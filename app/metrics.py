"""Deterministic account metrics.

These numbers are computed in Python, never by the language model; the model only
writes the qualitative parts of a report and the metrics are merged in afterwards.

Definitions
-----------
total_tweets   number of posts supplied in the request.
avg_likes / avg_retweets / avg_replies
               arithmetic mean over all supplied posts, rounded to 2 decimals.
engagement_rate (percent, 2 decimals), interactions = likes + retweets + replies.
               * If at least one post has a positive ``views`` value:
                 sum(interactions of posts with views > 0) / sum(views of those posts) * 100.
               * Otherwise, if followers > 0:
                 mean(interactions per post) / followers * 100  (per-post rate vs audience size).
               * Otherwise 0.
follower_count / following_count  copied from the profile.
top post       the post with the highest interactions (likes + retweets + replies); on a tie
               the earliest post in the request wins. It is not a response field: the
               prompt marks that post so the model can discuss it.

Rounding is half-to-even via ``round`` at 2 decimals, applied once at the end.
"""
from collections.abc import Sequence

from .models import Post, UserData
from .output_schemas import TwitterMetrics


def interactions(post: Post) -> int:
    return post.likes + post.retweets + post.replies


def engagement_rate(posts: Sequence[Post], followers: int) -> float:
    if not posts:
        return 0.0
    viewed = [p for p in posts if p.views and p.views > 0]
    if viewed:
        total_views = sum(p.views for p in viewed)
        return round(sum(interactions(p) for p in viewed) / total_views * 100, 2)
    if followers > 0:
        mean_interactions = sum(interactions(p) for p in posts) / len(posts)
        return round(mean_interactions / followers * 100, 2)
    return 0.0


def compute_metrics(user: UserData, posts: Sequence[Post]) -> TwitterMetrics:
    n = len(posts)

    def avg(values) -> float:
        return round(sum(values) / n, 2) if n else 0.0

    return TwitterMetrics(
        total_tweets=n,
        avg_likes=avg(p.likes for p in posts),
        avg_retweets=avg(p.retweets for p in posts),
        avg_replies=avg(p.replies for p in posts),
        engagement_rate=engagement_rate(posts, user.followers),
        follower_count=user.followers,
        following_count=user.following,
    )


def top_post_index(posts: Sequence[Post]) -> int | None:
    """Zero-based index of the post with the most interactions (first one wins ties)."""
    if not posts:
        return None
    return max(range(len(posts)), key=lambda i: (interactions(posts[i]), -i))
