"""AI Engine package owned by Kirti (RAG & LLM Eval Lead).

Automatically uses zero-secret-key local RAG engine when USE_MOCK_AI=true or OPENAI_API_KEY is empty.
"""

from app.config import settings
from app.contracts import AIEngineProtocol
from ai_engine.mock_engine import MockAIEngine


def get_ai_engine() -> AIEngineProtocol:
    """Return active AI engine (full OpenAI RAG+Eval when key + USE_MOCK_AI=false, else zero-key local RAG)."""
    if settings.use_mock_ai or not settings.openai_api_key.strip():
        return MockAIEngine()

    from ai_engine.rag import RavensAIEngine

    return RavensAIEngine()
