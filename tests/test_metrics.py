from app.metrics import compute_metrics, engagement_rate, interactions, top_post_index
from app.models import Post, UserData


def posts():
    return [
        Post(likes=10, retweets=2, replies=3, views=1000),
        Post(likes=0, retweets=0, replies=0, views=500),
        Post(likes=40, retweets=10, replies=10, views=None),
    ]


def test_averages_and_totals():
    m = compute_metrics(UserData(followers=200, following=50), posts())
    assert m.total_tweets == 3
    assert m.avg_likes == round(50 / 3, 2)
    assert m.avg_retweets == 4.0
    assert m.avg_replies == round(13 / 3, 2)
    assert (m.follower_count, m.following_count) == (200, 50)


def test_engagement_rate_uses_views_when_available():
    # only posts with views>0 count: (15 + 0) / 1500 * 100
    assert engagement_rate(posts(), followers=200) == 1.0


def test_engagement_rate_falls_back_to_followers():
    no_views = [Post(likes=10, retweets=0, replies=0), Post(likes=30, retweets=0, replies=0)]
    assert engagement_rate(no_views, followers=1000) == 2.0  # mean 20 / 1000


def test_engagement_rate_zero_cases():
    assert engagement_rate([], 100) == 0.0
    assert engagement_rate([Post(likes=5)], 0) == 0.0


def test_empty_posts():
    m = compute_metrics(UserData(), [])
    assert m.total_tweets == 0 and m.avg_likes == 0 and m.engagement_rate == 0


def test_top_post():
    assert top_post_index(posts()) == 2
    assert top_post_index([]) is None
    assert top_post_index([Post(likes=1), Post(likes=1)]) == 0


def test_engagement_rate_hand_computed_example():
    # (10+2+3) + (0) over (1000 + 500) views; the third post has no views and is excluded.
    assert engagement_rate(posts(), followers=999999) == round(15 / 1500 * 100, 2)


def test_zero_views_counts_as_missing():
    zero = [Post(likes=10, views=0), Post(likes=30, views=0)]
    assert engagement_rate(zero, followers=1000) == 2.0


def test_followers_fallback_is_mean_per_post_not_sum():
    assert engagement_rate([Post(likes=100)] * 4, followers=1000) == 10.0


def test_rounding_to_two_decimals():
    assert engagement_rate([Post(likes=1, views=3)], 0) == 33.33
    assert engagement_rate([Post(likes=2, views=3)], 0) == 66.67


def test_rate_can_exceed_100_when_interactions_exceed_views():
    assert engagement_rate([Post(likes=30, views=10)], 0) == 300.0


def test_unviewed_posts_do_not_dilute_the_view_based_rate():
    assert engagement_rate([Post(likes=5, views=100), Post(likes=999)], 10) == 5.0


def test_averages_include_posts_without_views():
    m = compute_metrics(UserData(), [Post(likes=1), Post(likes=2, views=50)])
    assert m.avg_likes == 1.5 and m.total_tweets == 2


def test_followers_zero_and_no_views_is_zero():
    assert engagement_rate([Post(likes=5), Post(likes=7)], 0) == 0.0


def test_interactions_sums_three_counters():
    assert interactions(Post(likes=1, retweets=2, replies=3)) == 6
