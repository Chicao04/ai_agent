"""
llm_client.py - Universal LLM Client hỗ trợ nhiều provider

Hỗ trợ:
- Google Gemini (gemini-2.0-flash, gemini-1.5-pro, ...)
- OpenAI (gpt-4o, gpt-4o-mini, ...)
- Anthropic Claude (claude-3-5-sonnet, claude-3-haiku, ...)

Sử dụng Factory Pattern để tạo đúng client theo config.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.utils.config import Config

logger = get_logger(__name__)


# ── Data Classes ───────────────────────────────────────────

@dataclass
class Message:
    """Đại diện cho một tin nhắn trong conversation."""
    role: str  # "user" | "assistant" | "system"
    content: str


@dataclass
class LLMResponse:
    """Kết quả trả về từ LLM."""
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency: float = 0.0
    raw_response: Any = field(default=None, repr=False)

    @property
    def total_cost_estimate(self) -> float:
        """Ước tính chi phí (USD) - rough estimate."""
        # Giá rough estimate per 1M tokens
        price_per_m = {
            "gemini-2.0-flash": 0.075,
            "gemini-1.5-pro": 1.25,
            "gpt-4o-mini": 0.15,
            "gpt-4o": 2.50,
            "claude-3-haiku-20240307": 0.25,
            "claude-3-5-sonnet-20241022": 3.00,
        }
        price = price_per_m.get(self.model, 1.0)
        return (self.total_tokens / 1_000_000) * price


# ── Abstract Base ──────────────────────────────────────────

class LLMClient(ABC):
    """Abstract base class cho tất cả LLM clients."""

    def __init__(self, config: "Config") -> None:
        self.config = config
        self.provider = config.llm_provider
        self.model = config.active_model_name
        self._total_tokens_used = 0
        self._total_calls = 0

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """
        Gọi LLM và trả về response.
        
        Args:
            messages: Lịch sử conversation
            temperature: Độ ngẫu nhiên (0.0 - 2.0)
            max_tokens: Số token tối đa của response
            system_prompt: System instruction (override config)
        """
        ...

    async def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Shortcut: gọi LLM với một prompt đơn giản, trả về text."""
        messages = [Message(role="user", content=prompt)]
        response = await self.generate(messages, **kwargs)
        return response.content

    @property
    def stats(self) -> dict:
        """Thống kê sử dụng LLM."""
        return {
            "total_calls": self._total_calls,
            "total_tokens": self._total_tokens_used,
            "provider": self.provider,
            "model": self.model,
        }


# ── Gemini Client ──────────────────────────────────────────

class GeminiClient(LLMClient):
    """Google Gemini API Client."""

    def __init__(self, config: "Config") -> None:
        super().__init__(config)
        self._client = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            import google.generativeai as genai  # type: ignore
            genai.configure(api_key=self.config.gemini_api_key)
            self._genai = genai
            self._client = genai.GenerativeModel(self.model)
            logger.info(f"Gemini client khởi tạo thành công: {self.model}")
        except ImportError:
            raise ImportError(
                "Cần cài google-generativeai: pip install google-generativeai"
            )
        except Exception as e:
            logger.error(f"Lỗi khởi tạo Gemini client: {e}")
            raise

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        start_time = time.time()
        temp = temperature if temperature is not None else self.config.agent_temperature
        max_tok = max_tokens or self.config.agent_max_tokens

        # Format messages cho Gemini
        history = []
        for msg in messages[:-1]:  # Tất cả trừ tin nhắn cuối
            role = "user" if msg.role == "user" else "model"
            history.append({"role": role, "parts": [msg.content]})

        last_message = messages[-1].content if messages else ""

        try:
            generation_config = self._genai.types.GenerationConfig(
                temperature=temp,
                max_output_tokens=max_tok,
            )

            chat = self._client.start_chat(history=history)
            response = await chat.send_message_async(
                last_message,
                generation_config=generation_config,
            )

            content = response.text
            usage = response.usage_metadata if hasattr(response, "usage_metadata") else None
            prompt_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
            completion_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
            total_tokens = prompt_tokens + completion_tokens

            self._total_tokens_used += total_tokens
            self._total_calls += 1

            llm_response = LLMResponse(
                content=content,
                model=self.model,
                provider="gemini",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency=time.time() - start_time,
                raw_response=response,
            )

            logger.llm_call("gemini", self.model, total_tokens)  # type: ignore
            return llm_response

        except Exception as e:
            logger.error(f"Gemini API lỗi: {e}")
            raise


# ── OpenAI Client ──────────────────────────────────────────

class OpenAIClient(LLMClient):
    """OpenAI GPT API Client."""

    def __init__(self, config: "Config") -> None:
        super().__init__(config)
        self._client = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            from openai import AsyncOpenAI  # type: ignore
            self._client = AsyncOpenAI(
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_base_url,
            )
            logger.info(f"OpenAI client khởi tạo thành công: {self.model}")
        except ImportError:
            raise ImportError("Cần cài openai: pip install openai")

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        start_time = time.time()
        temp = temperature if temperature is not None else self.config.agent_temperature
        max_tok = max_tokens or self.config.agent_max_tokens

        # Format messages
        oai_messages = []
        if system_prompt:
            oai_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            oai_messages.append({"role": msg.role, "content": msg.content})

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=oai_messages,
                temperature=temp,
                max_tokens=max_tok,
            )

            content = response.choices[0].message.content or ""
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0

            self._total_tokens_used += total_tokens
            self._total_calls += 1

            llm_response = LLMResponse(
                content=content,
                model=self.model,
                provider="openai",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency=time.time() - start_time,
                raw_response=response,
            )

            logger.llm_call("openai", self.model, total_tokens)  # type: ignore
            return llm_response

        except Exception as e:
            logger.error(f"OpenAI API lỗi: {e}")
            raise


# ── Anthropic Client ───────────────────────────────────────

class AnthropicClient(LLMClient):
    """Anthropic Claude API Client."""

    def __init__(self, config: "Config") -> None:
        super().__init__(config)
        self._client = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            from anthropic import AsyncAnthropic  # type: ignore
            self._client = AsyncAnthropic(api_key=self.config.anthropic_api_key)
            logger.info(f"Anthropic client khởi tạo thành công: {self.model}")
        except ImportError:
            raise ImportError("Cần cài anthropic: pip install anthropic")

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        start_time = time.time()
        temp = temperature if temperature is not None else self.config.agent_temperature
        max_tok = max_tokens or self.config.agent_max_tokens

        # Format messages (Anthropic không nhận role="system" trong messages)
        anthropic_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
            if msg.role != "system"
        ]

        system = system_prompt or ""

        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=max_tok,
                temperature=temp,
                system=system,
                messages=anthropic_messages,
            )

            content = response.content[0].text if response.content else ""
            usage = response.usage
            prompt_tokens = usage.input_tokens if usage else 0
            completion_tokens = usage.output_tokens if usage else 0

            self._total_tokens_used += prompt_tokens + completion_tokens
            self._total_calls += 1

            llm_response = LLMResponse(
                content=content,
                model=self.model,
                provider="anthropic",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency=time.time() - start_time,
                raw_response=response,
            )

            logger.llm_call("anthropic", self.model, prompt_tokens + completion_tokens)  # type: ignore
            return llm_response

        except Exception as e:
            logger.error(f"Anthropic API lỗi: {e}")
            raise


# ── Factory Function ───────────────────────────────────────

def create_llm_client(config: "Config") -> LLMClient:
    """
    Factory function - tạo đúng LLM client theo config.
    
    Usage:
        from src.models import create_llm_client
        from src.utils.config import get_config
        
        client = create_llm_client(get_config())
        response = await client.generate([Message("user", "Xin chào!")])
    """
    providers = {
        "gemini": GeminiClient,
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }

    provider = config.llm_provider
    client_class = providers.get(provider)

    if not client_class:
        raise ValueError(
            f"Provider '{provider}' không được hỗ trợ. "
            f"Chọn một trong: {list(providers.keys())}"
        )

    logger.info(f"Khởi tạo LLM client: provider={provider}")
    return client_class(config)
