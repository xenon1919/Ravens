"""AI Engine package owned by Person B (RAG & LLM Eval Lead).

Toggle USE_MOCK_AI=false in .env once real RAG + LLM Eval implementations are ready.
"""

from app.config import settings
from app.contracts import AIEngineProtocol
from ai_engine.mock_engine import MockAIEngine


def get_ai_engine() -> AIEngineProtocol:
    """Return the active AI engine (mock for parallel UI/audio dev, or real RAG+Eval engine)."""
    if settings.use_mock_ai:
        return MockAIEngine()

    from ai_engine.rag import RavensAIEngine

    return RavensAIEngine()
