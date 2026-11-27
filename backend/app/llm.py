import os

from langchain_core.language_models.chat_models import BaseChatModel

from .config import get_settings


def get_chat_model() -> BaseChatModel | None:
    settings = get_settings()

    if settings.llm_provider.lower() == "openai" and os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, temperature=0)

    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.google_model, temperature=0)

    return None
