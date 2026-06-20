import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from app.schemas import ChatMessage


class LLMRouter:
    SUMMARY_MODELS = {
        "openai": "openai:gpt-4o-mini",
        "anthropic": "anthropic:claude-3-haiku-20240307",
        "gemini": "gemini:gemini-1.5-flash",
        "groq": "groq:llama3-8b-8192",
        "ollama": "ollama:llama3",
    }

    def summary_model_for(self, active_model: str) -> str:
        provider = self.provider_for(active_model)
        try:
            return self.SUMMARY_MODELS[provider]
        except KeyError as exc:
            raise ValueError(f"No summary model configured for provider: {provider}") from exc

    async def stream(
        self,
        model_name: str,
        api_key: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[str]:
        provider, model = self._split_model(model_name)

        if provider == "openai":
            async for token in self._stream_openai(model, api_key, messages):
                yield token
            return

        if provider == "anthropic":
            async for token in self._stream_anthropic(model, api_key, messages):
                yield token
            return

        if provider == "gemini":
            async for token in self._stream_gemini(model, api_key, messages):
                yield token
            return

        if provider == "groq":
            async for token in self._stream_openai_compatible(
                model, api_key, messages, "https://api.groq.com/openai/v1"
            ):
                yield token
            return

        if provider == "ollama":
            async for token in self._stream_ollama(model, messages):
                yield token
            return

        raise ValueError(f"Unsupported model provider: {provider}")

    def provider_for(self, model_name: str) -> str:
        provider, _ = self._split_model(model_name)
        return provider

    def _split_model(self, model_name: str) -> tuple[str, str]:
        if ":" not in model_name:
            raise ValueError("Model must use provider:model format.")
        provider, model = model_name.split(":", 1)
        return provider.strip().lower(), model.strip()

    async def _stream_openai(
        self,
        model: str,
        api_key: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[str]:
        async for token in self._stream_openai_compatible(model, api_key, messages):
            yield token

    async def _stream_openai_compatible(
        self,
        model: str,
        api_key: str,
        messages: list[ChatMessage],
        base_url: str | None = None,
    ) -> AsyncIterator[str]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        stream = await client.chat.completions.create(
            model=model,
            messages=[message.model_dump() for message in messages],
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            token = chunk.choices[0].delta.content
            if token:
                yield token

    async def _stream_ollama(
        self,
        model: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[str]:
        """Stream from a locally running Ollama server; no API key is used."""
        payload = {
            "model": model,
            "messages": [message.model_dump() for message in messages],
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", "http://127.0.0.1:11434/api/chat", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content")
                    if token:
                        yield token

    @staticmethod
    def is_authentication_error(exc: Exception) -> bool:
        """Normalise auth failures raised by each provider SDK."""
        try:
            from openai import AuthenticationError as OpenAIAuthenticationError

            if isinstance(exc, OpenAIAuthenticationError):
                return True
        except ImportError:
            pass
        try:
            from anthropic import AuthenticationError as AnthropicAuthenticationError

            if isinstance(exc, AnthropicAuthenticationError):
                return True
        except ImportError:
            pass

        # Gemini's SDK does not expose one stable AuthenticationError class.
        return getattr(exc, "status_code", None) in {401, 403}

    async def _stream_anthropic(
        self,
        model: str,
        api_key: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[str]:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=api_key)
        system_parts = [message.content for message in messages if message.role == "system"]
        chat_messages = [
            {"role": message.role, "content": message.content}
            for message in messages
            if message.role in {"user", "assistant"}
        ]

        async with client.messages.stream(
            model=model,
            max_tokens=2048,
            system="\n\n".join(system_parts) or None,
            messages=chat_messages,
        ) as stream:
            async for token in stream.text_stream:
                if token:
                    yield token

    async def _stream_gemini(
        self,
        model: str,
        api_key: str,
        messages: list[ChatMessage],
    ) -> AsyncIterator[str]:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        prompt = self._gemini_prompt(messages)
        gemini_model = genai.GenerativeModel(model)
        response_stream = await asyncio.to_thread(
            gemini_model.generate_content,
            prompt,
            stream=True,
        )

        sentinel = object()
        while True:
            chunk = await asyncio.to_thread(next, response_stream, sentinel)
            if chunk is sentinel:
                break
            text = getattr(chunk, "text", None)
            if text:
                yield text

    def _gemini_prompt(self, messages: list[ChatMessage]) -> str:
        lines: list[str] = []
        for message in messages:
            label = {
                "system": "System",
                "user": "User",
                "assistant": "Assistant",
            }[message.role]
            lines.append(f"{label}: {message.content}")
        lines.append("Assistant:")
        return "\n\n".join(lines)
