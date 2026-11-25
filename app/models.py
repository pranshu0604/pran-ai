"""Typed, size-capped request models.

Every free-text field has a hard cap (the table in the README mirrors these constants).
Oversized input is rejected with a 422 whose body names the offending field but never
echoes the submitted value (see main.py).

Leniency is deliberate, because the Next.js client builds payloads from database rows:
unknown keys are ignored, ``null`` is accepted for optional text/number fields and
coerced to an empty string / zero, and both ``role`` and ``role_aspiration`` are accepted
on a profile.
"""
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

# Caps (documented in the README).
MAX_POSTS = 100
MAX_POST_CHARS = 4000
MAX_USERNAME_CHARS = 100  # display names are passed as usernames by the welcome greeting
MAX_BIO_CHARS = 500
MAX_ROLE_CHARS = 300
MAX_CUSTOM_PROMPT_CHARS = 2000
MAX_TWEET_CONTEXT_CHARS = 2000
MAX_CONTEXT_ITEMS = 5
MAX_CONTEXT_ITEM_CHARS = 10000
MAX_COUNT = 10**10

Tier = Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]


def _none_to(default):
    def convert(value):
        return default if value is None else value
    return BeforeValidator(convert)


Count = Annotated[int, Field(ge=0, le=MAX_COUNT), _none_to(0)]
OptCount = Annotated[int, Field(ge=0, le=MAX_COUNT)] | None
ContextItem = Annotated[str, Field(max_length=MAX_CONTEXT_ITEM_CHARS)]
ContextList = Annotated[
    list[ContextItem] | None, Field(default=None, max_length=MAX_CONTEXT_ITEMS), _none_to(None)
]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class UserData(_Base):
    username: Annotated[str, Field(max_length=MAX_USERNAME_CHARS), _none_to("Unknown")] = "Unknown"
    bio: Annotated[str, Field(max_length=MAX_BIO_CHARS), _none_to("")] = ""
    role_aspiration: Annotated[str, Field(max_length=MAX_ROLE_CHARS), _none_to("")] = ""
    role: Annotated[str, Field(max_length=MAX_ROLE_CHARS), _none_to("")] = ""
    followers: Count = 0
    following: Count = 0


class Post(_Base):
    content: Annotated[str, Field(max_length=MAX_POST_CHARS), _none_to("")] = ""
    likes: Count = 0
    retweets: Count = 0
    replies: Count = 0
    views: OptCount = None
    isPinned: bool | None = None
    isRetweet: bool | None = None
    isQuote: bool | None = None
    hasMedia: bool | None = None


class TwitterPerformanceRequest(_Base):
    user_data: UserData
    posts_data: Annotated[list[Post], Field(max_length=MAX_POSTS)]
    target_tier: Tier
    previous_reports: ContextList = None


class TwitterSuggestionsRequest(_Base):
    user_data: UserData
    target_tier: Tier
    based_on_report: Annotated[str, Field(max_length=MAX_CONTEXT_ITEM_CHARS)] | None = None
    custom_prompt: Annotated[str, Field(max_length=MAX_CUSTOM_PROMPT_CHARS)] | None = None
    previous_suggestions: ContextList = None


class ReplySuggestionRequest(_Base):
    tweet_context: Annotated[str, Field(min_length=1, max_length=MAX_TWEET_CONTEXT_CHARS)]
    user_profile: UserData


class CustomPromptRequest(_Base):
    custom_prompt: Annotated[str, Field(min_length=1, max_length=MAX_CUSTOM_PROMPT_CHARS)]
    platform_type: Literal["X"]
    user_context: UserData
    previous_reports: ContextList = None
    previous_suggestions: ContextList = None
