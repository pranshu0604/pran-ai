# ORM AI Service

AI-powered microservice for generating performance reports and content suggestions for X/Twitter and GitHub using LangChain, LangGraph, and FastAPI.

## Overview

This service provides structured AI outputs for:
- **Performance Reports**: Analyze Twitter/X and GitHub accounts with metrics, sentiment analysis, and scoring
- **Content Suggestions**: Generate personalized content recommendations (bio, posts, commits, PRs)
- **Reply Suggestions**: AI-powered tweet reply suggestions
- **Custom Prompts**: Handle custom user requests (paid feature)

## Architecture

```
ai/
├── app/
│   ├── main.py              # FastAPI application
│   ├── routes.py            # API endpoints
│   ├── langchain_service.py # LangChain service with structured outputs
│   ├── output_schemas.py    # Pydantic schemas for structured outputs
│   ├── llm.py              # Legacy LLM client
│   └── schemas.py          # Legacy schemas
├── tests/                   # Test files
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker configuration
└── .env.example            # Environment variables template
```

## Tech Stack

- **FastAPI**: Modern async web framework
- **LangChain**: LLM orchestration and structured outputs
- **LangGraph**: Workflow orchestration (future enhancements)
- **Pydantic**: Data validation and serialization
- **OpenAI**: LLM provider (or OpenAI-compatible endpoints)

## Setup

### 1. Install Dependencies

```bash
cd ai
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

Edit `.env` with your settings:

```env
# For OpenAI
OPENAI_API_KEY=your-openai-api-key

# OR for OpenAI-compatible endpoint
OPENAI_COMPAT_BASE_URL=https://integrate.api.nvidia.com/v1
MODEL_NAME=nvidia/llama-3.1-nemotron-ultra-253b-v1
MODEL_API_KEY=your-api-key

# Server
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
```

### 3. Run the Service

Development mode:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Production mode:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 4. Using Docker

Build:
```bash
docker build -t orm-ai-service .
```

Run:
```bash
docker run -p 8000:8000 --env-file .env orm-ai-service
```

## API Endpoints

### Health Check
```
GET /v1/health
```

### Performance Reports

#### Twitter/X Report
```
POST /v1/reports/twitter
```

**Request Body:**
```json
{
  "user_data": {
    "username": "johndoe",
    "bio": "Developer & creator",
    "followers": 1500,
    "following": 300
  },
  "posts_data": [
    {
      "content": "Just shipped a new feature...",
      "likes": 50,
      "retweets": 10,
      "replies": 5
    }
  ],
  "target_tier": "INTERMEDIATE",
  "previous_reports": ["Previous report summary..."]
}
```

**Response:**
```json
{
  "metrics": {
    "total_tweets": 150,
    "avg_likes": 25.5,
    "avg_retweets": 5.2,
    "engagement_rate": 3.5
  },
  "sentiment": {
    "overall_sentiment": "positive",
    "sentiment_score": 0.75,
    "top_keywords": ["developer", "coding", "tech"]
  },
  "relevance_score": 78,
  "overall_score": 82,
  "strengths": ["Consistent posting", "High engagement"],
  "areas_for_improvement": ["Increase retweets", "Use more hashtags"],
  "summary": "Strong performance with room for growth..."
}
```

#### GitHub Report
```
POST /v1/reports/github
```

Similar structure with GitHub-specific metrics.

### Content Suggestions

#### Twitter Suggestions
```
POST /v1/suggestions/twitter
```

**Request Body:**
```json
{
  "user_data": {
    "username": "johndoe",
    "bio": "Developer",
    "role_aspiration": "Tech influencer"
  },
  "target_tier": "INTERMEDIATE",
  "based_on_report": "Performance report summary...",
  "custom_prompt": "Focus on engagement tactics"
}
```

**Response:**
```json
{
  "bio_suggestion": {
    "suggested_bio": "Full-stack dev | Building in public | Sharing coding tips",
    "reasoning": "Concise and engaging..."
  },
  "tweet_suggestions": [
    {
      "content": "Here's a quick tip for React developers...",
      "hashtags": ["#ReactJS", "#WebDev"],
      "best_time_to_post": "9 AM on weekdays"
    }
  ],
  "suggested_posting_volume": "2-3 times per day",
  "accounts_to_follow": ["@reactjs", "@vercel"],
  "engagement_strategy": "Reply to 5-10 tweets daily..."
}
```

#### GitHub Suggestions
```
POST /v1/suggestions/github
```

Similar structure with GitHub-specific suggestions.

#### Reply Suggestions
```
POST /v1/suggestions/reply
```

**Request Body:**
```json
{
  "tweet_context": "Just learned about React Server Components!",
  "user_profile": {
    "username": "johndoe",
    "bio": "Full-stack developer",
    "role": "Developer"
  }
}
```

### Custom Prompts (Paid Feature)
```
POST /v1/custom-prompt
```

**Request Body:**
```json
{
  "custom_prompt": "How can I grow my GitHub presence in the AI/ML space?",
  "platform_type": "GITHUB",
  "user_context": {
    "username": "johndoe",
    "role_aspiration": "AI researcher"
  },
  "previous_reports": ["Report 1...", "Report 2..."],
  "previous_suggestions": ["Suggestion 1..."]
}
```

## Integration with Next.js App

### Example API Call from Next.js

```typescript
// app/api/ai/twitter-report/route.ts
export async function POST(req: Request) {
  const body = await req.json();

  const response = await fetch('http://localhost:8000/v1/reports/twitter', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      user_data: body.userData,
      posts_data: body.postsData,
      target_tier: body.targetTier,
      previous_reports: body.previousReports,
    }),
  });

  const report = await response.json();

  // Save to database via Prisma
  await prisma.performanceReport.create({
    data: {
      userId: body.userId,
      platformConnectionId: body.platformConnectionId,
      content: JSON.stringify(report),
      score: report.overall_score,
      metrics: report.metrics,
    },
  });

  return Response.json(report);
}
```

## Structured Output Schemas

All AI outputs use strict Pydantic schemas for validation:

- **TwitterPerformanceReport**: Complete Twitter analysis
- **GitHubPerformanceReport**: Complete GitHub analysis
- **TwitterContentSuggestions**: Tweet and bio suggestions
- **GitHubContentSuggestions**: Commit, PR, and issue suggestions
- **ReplySuggestion**: Tweet reply recommendations
- **CustomPromptResponse**: Custom user request responses

This ensures:
- Consistent output format
- Type safety
- Easy database storage
- Frontend integration

## Testing

Run tests:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=app tests/
```

## Development

### Adding New Features

1. Define Pydantic schema in `output_schemas.py`
2. Create service method in `langchain_service.py`
3. Add API endpoint in `routes.py`
4. Update this README

### Best Practices

- Use structured outputs for all AI responses
- Include context from previous reports/suggestions
- Validate all inputs with Pydantic
- Log errors with proper context
- Handle rate limits gracefully
- Return meaningful error messages

## Deployment

### Docker Deployment

```bash
docker build -t orm-ai-service:latest .
docker run -d -p 8000:8000 --env-file .env --name orm-ai orm-ai-service:latest
```

### Production Checklist

- [ ] Set proper CORS origins in production
- [ ] Use environment variables for all secrets
- [ ] Configure rate limiting
- [ ] Set up monitoring and logging
- [ ] Use HTTPS for all connections
- [ ] Scale with multiple workers
- [ ] Set up health checks
- [ ] Configure timeouts

## Monitoring

Access API documentation:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Troubleshooting

### LLM not responding
- Check API key is set correctly
- Verify base URL (if using OpenAI-compatible endpoint)
- Check logs for detailed error messages

### CORS errors
- Configure `ALLOWED_ORIGINS` in .env
- Update CORS middleware in `main.py`

### Slow responses
- LLM calls can take 5-30 seconds
- Consider implementing caching
- Use streaming for better UX

## Future Enhancements

- [ ] LangGraph workflows for multi-step analysis
- [ ] Caching layer for frequent requests
- [ ] Rate limiting per user
- [ ] Batch processing for multiple accounts
- [ ] Real-time streaming responses
- [ ] A/B testing for prompt optimization
- [ ] Custom model fine-tuning

## License

Part of the ORM application.
