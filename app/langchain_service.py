"""
LangChain service for generating structured AI outputs.
Uses LangChain with structured output parsing and LangGraph for workflows.
"""
import os
from typing import Optional, List, Dict, Any, AsyncIterator, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .config import provider_settings
from .output_schemas import (
    TwitterPerformanceReport,
    TwitterContentSuggestions,
    ReplySuggestion,
    CustomPromptResponse,
)

def recent_context(items: Optional[List[str]], fallback: str) -> str:
    return "\n---\n".join(item[:1000] for item in items[:2]) if items else fallback


class LangChainService:
    """Service for generating AI content using LangChain with structured outputs"""

    def __init__(self):
        api_key, base_url, model = provider_settings()
        self.llm = self._client(api_key, base_url, model)
        suggestions_model = os.environ.get("SUGGESTIONS_MODEL_NAME") or model
        self.suggestions_llm = self._client(api_key, base_url, suggestions_model)

    @staticmethod
    def _client(api_key: str, base_url: str, model: str):
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.3,
            max_tokens=2048,
            timeout=45,
            max_retries=0,
        ).bind(response_format={"type": "json_object"})

    def _build_twitter_report_prompt(
        self,
        user_data: Dict[str, Any],
        posts_data: List[Dict[str, Any]],
        target_tier: str,
        previous_reports: Optional[List[str]] = None,
    ) -> Tuple[ChatPromptTemplate, PydanticOutputParser, Dict[str, Any]]:
        """Shared prompt/parser/inputs builder for both the blocking and streaming report paths"""

        parser = PydanticOutputParser(pydantic_object=TwitterPerformanceReport)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert social media analyst specializing in Twitter/X growth strategies.
You analyze accounts and provide detailed, actionable performance reports.
Your analysis should be tailored to the user's target tier: {target_tier}.

For BEGINNER tier: Focus on basic engagement metrics and fundamental growth strategies.
For INTERMEDIATE tier: Analyze content quality, engagement patterns, and niche positioning.
For ADVANCED tier: Deep dive into audience analytics, viral potential, and influence metrics.
For EXPERT tier: Provide sophisticated analysis of thought leadership, network effects, and brand authority.

{format_instructions}"""),
            ("user", """Analyze the following Twitter/X account data:

User Profile:
- Username: {username}
- Bio: {bio}
- Followers: {followers}
- Following: {following}

Recent Posts Analysis:
{posts_summary}

Target Tier: {target_tier}

Previous Reports Context (if any):
{previous_context}

Provide a comprehensive performance report with metrics, sentiment analysis, scores, and actionable insights.""")
        ])

        # Prepare posts summary
        posts_summary = "\n".join([
            f"- Tweet: {(post.get('content') or 'N/A')[:100]}... | "
            f"Likes: {post.get('likes', 0)} | Retweets: {post.get('retweets', 0)} | Replies: {post.get('replies', 0)} | "
            f"Views: {post.get('views', 'N/A')} | "
            f"{'[PINNED] ' if post.get('isPinned') else ''}"
            f"{'[RETWEET] ' if post.get('isRetweet') else ''}"
            f"{'[QUOTE] ' if post.get('isQuote') else ''}"
            f"{'[HAS_MEDIA] ' if post.get('hasMedia') else ''}"
            for post in posts_data[:10]  # Limit to 10 recent posts
        ])

        previous_context = recent_context(previous_reports, "No previous reports")

        inputs = {
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "followers": user_data.get("followers", 0),
            "following": user_data.get("following", 0),
            "posts_summary": posts_summary,
            "target_tier": target_tier,
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        }

        return prompt, parser, inputs

    async def generate_twitter_performance_report(
        self,
        user_data: Dict[str, Any],
        posts_data: List[Dict[str, Any]],
        target_tier: str,
        previous_reports: Optional[List[str]] = None,
    ) -> TwitterPerformanceReport:
        """Generate a performance report for Twitter/X account (blocking, non-streaming)"""

        prompt, parser, inputs = self._build_twitter_report_prompt(
            user_data, posts_data, target_tier, previous_reports
        )
        chain = prompt | self.llm | parser
        return await chain.ainvoke(inputs)

    async def stream_twitter_performance_report(
        self,
        user_data: Dict[str, Any],
        posts_data: List[Dict[str, Any]],
        target_tier: str,
        previous_reports: Optional[List[str]] = None,
    ) -> AsyncIterator[str]:
        """Stream raw tokens of the report as they're generated. The caller is
        responsible for accumulating the text and parsing it into TwitterPerformanceReport
        once the stream ends (see parse_twitter_report)."""

        prompt, _parser, inputs = self._build_twitter_report_prompt(
            user_data, posts_data, target_tier, previous_reports
        )
        stream_chain = prompt | self.llm
        async for chunk in stream_chain.astream(inputs):
            if chunk.text:
                yield chunk.text

    def parse_twitter_report(self, raw_text: str) -> TwitterPerformanceReport:
        """Parse the accumulated raw text from stream_twitter_performance_report into the structured report"""
        parser = PydanticOutputParser(pydantic_object=TwitterPerformanceReport)
        return parser.parse(raw_text)

    def _build_twitter_suggestions_prompt(
        self,
        user_data: Dict[str, Any],
        target_tier: str,
        based_on_report: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> Tuple[ChatPromptTemplate, PydanticOutputParser, Dict[str, Any]]:
        """Shared prompt/parser/inputs builder for both the blocking and streaming suggestions paths"""

        parser = PydanticOutputParser(pydantic_object=TwitterContentSuggestions)

        system_message = """You are an expert Twitter/X content strategist.
You create personalized content suggestions to help users grow their presence.
Your suggestions should be tailored to the user's target tier: {target_tier}.

{format_instructions}"""

        user_message = """Create content suggestions for this Twitter/X account:

User Profile:
- Username: {username}
- Bio: {bio}
- Role/Aspiration: {role_aspiration}
- Target Tier: {target_tier}

Performance Report Context:
{report_context}

Custom Request (if any):
{custom_prompt}

Previous Suggestions Context:
{previous_context}

Provide actionable content suggestions including bio, tweets, posting strategy, and growth tactics."""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("user", user_message)
        ])

        report_context = based_on_report if based_on_report else "No performance report available"
        previous_context = recent_context(previous_suggestions, "No previous suggestions")

        inputs = {
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "role_aspiration": user_data.get("role_aspiration", "Not specified"),
            "target_tier": target_tier,
            "report_context": report_context,
            "custom_prompt": custom_prompt or "None",
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        }

        return prompt, parser, inputs

    async def generate_twitter_content_suggestions(
        self,
        user_data: Dict[str, Any],
        target_tier: str,
        based_on_report: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> TwitterContentSuggestions:
        """Generate content suggestions for Twitter/X (blocking, non-streaming)"""

        prompt, parser, inputs = self._build_twitter_suggestions_prompt(
            user_data, target_tier, based_on_report, custom_prompt, previous_suggestions
        )
        chain = prompt | self.suggestions_llm | parser
        return await chain.ainvoke(inputs)

    async def stream_twitter_content_suggestions(
        self,
        user_data: Dict[str, Any],
        target_tier: str,
        based_on_report: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> AsyncIterator[str]:
        """Stream raw tokens of the suggestions as they're generated; parse with
        parse_twitter_suggestions() once the stream ends."""

        prompt, _parser, inputs = self._build_twitter_suggestions_prompt(
            user_data, target_tier, based_on_report, custom_prompt, previous_suggestions
        )
        stream_chain = prompt | self.suggestions_llm
        async for chunk in stream_chain.astream(inputs):
            if chunk.text:
                yield chunk.text

    def parse_twitter_suggestions(self, raw_text: str) -> TwitterContentSuggestions:
        """Parse the accumulated raw text from stream_twitter_content_suggestions"""
        parser = PydanticOutputParser(pydantic_object=TwitterContentSuggestions)
        return parser.parse(raw_text)

    async def generate_reply_suggestion(
        self,
        tweet_context: str,
        user_profile: Dict[str, Any],
    ) -> ReplySuggestion:
        """Generate a suggested reply to a specific tweet"""

        parser = PydanticOutputParser(pydantic_object=ReplySuggestion)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at crafting engaging Twitter/X replies.
Create replies that are authentic, add value, and help build the user's presence.

{format_instructions}"""),
            ("user", """Generate a reply suggestion for this tweet:

Tweet Content:
{tweet_context}

User Profile:
- Username: {username}
- Bio: {bio}
- Role: {role}

Create an engaging, authentic reply that adds value and aligns with the user's profile.""")
        ])

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "tweet_context": tweet_context,
            "username": user_profile.get("username", "Unknown"),
            "bio": user_profile.get("bio", "No bio"),
            "role": user_profile.get("role", "Not specified"),
            "format_instructions": parser.get_format_instructions(),
        })

        return result

    async def generate_custom_prompt_response(
        self,
        custom_prompt: str,
        platform_type: str,
        user_context: Dict[str, Any],
        previous_reports: Optional[List[str]] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> CustomPromptResponse:
        """Generate response to a custom user prompt (paid feature)"""

        parser = PydanticOutputParser(pydantic_object=CustomPromptResponse)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert {platform_type} growth strategist.
Respond to the user's custom request with detailed, actionable insights.
Use the provided context to make your response personalized and relevant.

{format_instructions}"""),
            ("user", """User's Custom Request:
{custom_prompt}

User Context:
- Platform: {platform_type}
- Username: {username}
- Role/Aspiration: {role_aspiration}

Previous Reports:
{previous_reports}

Previous Suggestions:
{previous_suggestions}

Provide a detailed, actionable response to the user's request.""")
        ])

        reports_context = recent_context(previous_reports, "No previous reports")
        suggestions_context = recent_context(previous_suggestions, "No previous suggestions")

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "custom_prompt": custom_prompt,
            "platform_type": platform_type,
            "username": user_context.get("username", "Unknown"),
            "role_aspiration": user_context.get("role_aspiration", "Not specified"),
            "previous_reports": reports_context,
            "previous_suggestions": suggestions_context,
            "format_instructions": parser.get_format_instructions(),
        })

        return result


# Singleton instance
_langchain_service = None


def get_langchain_service() -> LangChainService:
    """Get or create singleton LangChain service instance"""
    global _langchain_service
    if _langchain_service is None:
        _langchain_service = LangChainService()
    return _langchain_service
