"""
LangChain service for generating structured AI outputs.
Uses LangChain with structured output parsing and LangGraph for workflows.
"""
import os
import logging
from typing import Optional, List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from .output_schemas import (
    TwitterPerformanceReport,
    GitHubPerformanceReport,
    TwitterContentSuggestions,
    GitHubContentSuggestions,
    ReplySuggestion,
    CustomPromptResponse,
)

log = logging.getLogger("ai.langchain_service")


class LangChainService:
    """Service for generating AI content using LangChain with structured outputs"""

    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("MODEL_API_KEY")
        self.base_url = os.environ.get("OPENAI_COMPAT_BASE_URL")
        self.model_name = os.environ.get("MODEL_NAME", "gpt-4")

        if not self.api_key:
            log.warning("No API key found. AI features will not work properly.")
            self.llm = None
        else:
            # Initialize LangChain ChatOpenAI with OpenAI-compatible base URL
            self.llm = ChatOpenAI(
                model=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None,
                temperature=0.7,
            )
            log.info(f"LangChain service initialized with model: {self.model_name}")

    async def generate_twitter_performance_report(
        self,
        user_data: Dict[str, Any],
        posts_data: List[Dict[str, Any]],
        target_tier: str,
        previous_reports: Optional[List[str]] = None,
    ) -> TwitterPerformanceReport:
        """Generate a performance report for Twitter/X account"""

        if not self.llm:
            raise ValueError("LLM not configured")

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
            f"- Tweet: {post.get('content', 'N/A')[:100]}... | "
            f"Likes: {post.get('likes', 0)} | Retweets: {post.get('retweets', 0)} | Replies: {post.get('replies', 0)} | "
            f"Views: {post.get('views', 'N/A')} | "
            f"{'[PINNED] ' if post.get('isPinned') else ''}"
            f"{'[RETWEET] ' if post.get('isRetweet') else ''}"
            f"{'[QUOTE] ' if post.get('isQuote') else ''}"
            f"{'[HAS_MEDIA] ' if post.get('hasMedia') else ''}"
            for post in posts_data[:10]  # Limit to 10 recent posts
        ])

        previous_context = "\n".join(previous_reports) if previous_reports else "No previous reports"

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "followers": user_data.get("followers", 0),
            "following": user_data.get("following", 0),
            "posts_summary": posts_summary,
            "target_tier": target_tier,
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        })

        return result

    async def generate_github_performance_report(
        self,
        user_data: Dict[str, Any],
        repos_data: List[Dict[str, Any]],
        target_tier: str,
        previous_reports: Optional[List[str]] = None,
    ) -> GitHubPerformanceReport:
        """Generate a performance report for GitHub account"""

        if not self.llm:
            raise ValueError("LLM not configured")

        parser = PydanticOutputParser(pydantic_object=GitHubPerformanceReport)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert software development analyst specializing in GitHub profile optimization.
You analyze developer profiles and provide detailed, actionable performance reports.
Your analysis should be tailored to the user's target tier: {target_tier}.

For BEGINNER tier: Focus on consistency, basic contributions, and learning patterns.
For INTERMEDIATE tier: Analyze code quality, project diversity, and collaboration.
For ADVANCED tier: Evaluate technical leadership, open-source impact, and community engagement.
For EXPERT tier: Assess innovation, industry influence, and ecosystem contributions.

{format_instructions}"""),
            ("user", """Analyze the following GitHub account data:

User Profile:
- Username: {username}
- Bio: {bio}
- Followers: {followers}
- Following: {following}
- Public Repos: {public_repos}

Repository Analysis:
{repos_summary}

Contribution Stats:
- Total Commits: {total_commits}
- Total PRs: {total_prs}
- Total Issues: {total_issues}

Target Tier: {target_tier}

Previous Reports Context (if any):
{previous_context}

Provide a comprehensive performance report with metrics, scores, and actionable insights.""")
        ])

        # Prepare repos summary
        repos_summary = "\n".join([
            f"- {repo.get('name', 'N/A')}: {repo.get('description', 'No description')[:80]}... | Stars: {repo.get('stars', 0)} | Language: {repo.get('language', 'N/A')}"
            for repo in repos_data[:10]  # Limit to 10 repos
        ])

        previous_context = "\n".join(previous_reports) if previous_reports else "No previous reports"

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "followers": user_data.get("followers", 0),
            "following": user_data.get("following", 0),
            "public_repos": user_data.get("public_repos", 0),
            "repos_summary": repos_summary,
            "total_commits": user_data.get("total_commits", 0),
            "total_prs": user_data.get("total_prs", 0),
            "total_issues": user_data.get("total_issues", 0),
            "target_tier": target_tier,
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        })

        return result

    async def generate_twitter_content_suggestions(
        self,
        user_data: Dict[str, Any],
        target_tier: str,
        based_on_report: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> TwitterContentSuggestions:
        """Generate content suggestions for Twitter/X"""

        if not self.llm:
            raise ValueError("LLM not configured")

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
        previous_context = "\n".join(previous_suggestions) if previous_suggestions else "No previous suggestions"

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "role_aspiration": user_data.get("role_aspiration", "Not specified"),
            "target_tier": target_tier,
            "report_context": report_context,
            "custom_prompt": custom_prompt or "None",
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        })

        return result

    async def generate_github_content_suggestions(
        self,
        user_data: Dict[str, Any],
        target_tier: str,
        based_on_report: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        previous_suggestions: Optional[List[str]] = None,
    ) -> GitHubContentSuggestions:
        """Generate content suggestions for GitHub"""

        if not self.llm:
            raise ValueError("LLM not configured")

        parser = PydanticOutputParser(pydantic_object=GitHubContentSuggestions)

        system_message = """You are an expert GitHub growth strategist.
You create personalized suggestions to help developers grow their GitHub presence.
Your suggestions should be tailored to the user's target tier: {target_tier}.

{format_instructions}"""

        user_message = """Create content suggestions for this GitHub account:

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

Provide actionable suggestions for commits, PRs, issues, bio, and overall growth strategy."""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("user", user_message)
        ])

        report_context = based_on_report if based_on_report else "No performance report available"
        previous_context = "\n".join(previous_suggestions) if previous_suggestions else "No previous suggestions"

        chain = prompt | self.llm | parser

        result = await chain.ainvoke({
            "username": user_data.get("username", "Unknown"),
            "bio": user_data.get("bio", "No bio"),
            "role_aspiration": user_data.get("role_aspiration", "Not specified"),
            "target_tier": target_tier,
            "report_context": report_context,
            "custom_prompt": custom_prompt or "None",
            "previous_context": previous_context,
            "format_instructions": parser.get_format_instructions(),
        })

        return result

    async def generate_reply_suggestion(
        self,
        tweet_context: str,
        user_profile: Dict[str, Any],
    ) -> ReplySuggestion:
        """Generate a suggested reply to a specific tweet"""

        if not self.llm:
            raise ValueError("LLM not configured")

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

        if not self.llm:
            raise ValueError("LLM not configured")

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

        reports_context = "\n---\n".join(previous_reports) if previous_reports else "No previous reports"
        suggestions_context = "\n---\n".join(previous_suggestions) if previous_suggestions else "No previous suggestions"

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
