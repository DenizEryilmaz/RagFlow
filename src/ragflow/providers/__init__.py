"""M5 answer synthesis providers (local Ollama + opt-in free-tier Gemini/Groq) with strict evidence verification."""

from .base import AnswerProvider, ProviderClaimDraft, ProviderResult, build_grounded_prompt, verify_provider_claims
from .cache import ProviderResponseCache
from .cloud import CloudQuotaExceededError, GeminiFreeProvider, GroqFreeProvider
from .ollama import OllamaAnswerProvider

__all__ = [
    "AnswerProvider",
    "CloudQuotaExceededError",
    "GeminiFreeProvider",
    "GroqFreeProvider",
    "OllamaAnswerProvider",
    "ProviderClaimDraft",
    "ProviderResponseCache",
    "ProviderResult",
    "build_grounded_prompt",
    "verify_provider_claims",
]
