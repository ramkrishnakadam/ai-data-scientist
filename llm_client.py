"""Single LLM interface. Agents work deterministically without an LLM; an LLM only
refines free-text fields. Swap in Databricks Model Serving by adding a subclass."""
from __future__ import annotations
import json, os
from typing import Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    available = False
    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError

    def structured(self, schema: Type[T], system: str, prompt: str, retries: int = 2) -> T:
        """Call the model, validate against the schema, feed errors back up to `retries` times."""
        err = ""
        for _ in range(retries + 1):
            raw = self.complete(system, prompt + (f"\n\nPrevious output failed validation:\n{err}\nReturn valid JSON only." if err else ""))
            try:
                return schema.model_validate(json.loads(raw[raw.index("{"): raw.rindex("}") + 1]))
            except (ValueError, ValidationError) as e:
                err = str(e)
        raise ValueError(f"LLM output failed schema validation after {retries} retries: {err}")


class NullLLM(LLMClient):
    available = False
    def complete(self, system, prompt):
        raise RuntimeError("No LLM configured")


class AnthropicLLM(LLMClient):
    available = True
    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model
    def complete(self, system, prompt):
        r = self.client.messages.create(model=self.model, max_tokens=2000, system=system,
                                        messages=[{"role": "user", "content": prompt}])
        return r.content[0].text


def get_llm() -> LLMClient:
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM()
        except Exception:
            pass
    return NullLLM()


def polish(llm: LLMClient, text: str, instruction: str) -> str:
    """Optionally rewrite a free-text field; always safe to fall back."""
    if not llm.available:
        return text
    try:
        return llm.complete("You are a precise data science writer. Do not add facts.", f"{instruction}\n\n{text}")
    except Exception:
        return text
