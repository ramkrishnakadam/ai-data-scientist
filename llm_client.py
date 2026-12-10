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


def find_claude_cli() -> str | None:
    """The `claude` CLI: $CLAUDE_CODE_BIN, then PATH, then the newest copy bundled with the VS Code extension."""
    import glob, re, shutil
    if os.getenv("CLAUDE_CODE_BIN") and os.path.exists(os.environ["CLAUDE_CODE_BIN"]):
        return os.environ["CLAUDE_CODE_BIN"]
    if shutil.which("claude"):
        return shutil.which("claude")
    hits = glob.glob(os.path.expanduser("~/.vscode*/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    ver = lambda p: [int(x) for x in re.findall(r"claude-code-(\d+)\.(\d+)\.(\d+)", p)[0]] if re.search(r"claude-code-\d+\.\d+\.\d+", p) else [0]
    return max(hits, key=ver) if hits else None


class ClaudeCodeLLM(LLMClient):
    """Uses your Claude Code login (no API key): runs `claude -p` headless, with no tools, in an empty folder
    so no project files or settings are read. Each call counts against your Claude plan's usage limits."""
    available = True
    def __init__(self, model: str = "sonnet", binary: str | None = None, timeout: int = 300):
        self.binary = binary or find_claude_cli()
        if not self.binary:
            raise RuntimeError("Claude Code CLI not found: install it, or set CLAUDE_CODE_BIN to the `claude` binary")
        self.model, self.timeout = model, timeout
    def complete(self, system, prompt):
        import subprocess, tempfile
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}   # use the Claude Code login
        with tempfile.TemporaryDirectory() as cwd:
            r = subprocess.run([self.binary, "-p", "--output-format", "json", "--model", self.model, "--max-turns", "1",
                                "--tools", "", "--system-prompt", system],
                               input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=cwd, env=env)
        try:
            out = json.loads(r.stdout)
        except ValueError:
            raise RuntimeError(f"claude CLI failed (exit {r.returncode}): {(r.stderr or r.stdout)[:300]}")
        if out.get("is_error") or out.get("subtype") not in (None, "success"):
            raise RuntimeError(f"claude CLI error: {str(out.get('result') or out)[:300]}")
        return out.get("result", "")


def get_llm(backend: str = "auto", model: str | None = None) -> LLMClient:
    """backend: auto (API key, else Claude Code CLI, else none) | anthropic | claude_code | none."""
    backend = (backend or "auto").lower()
    if backend in ("auto", "anthropic") and os.getenv("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM(**({"model": model} if model else {}))
        except Exception:
            pass
    if backend in ("auto", "claude_code"):
        try:
            return ClaudeCodeLLM(**({"model": model} if model else {}))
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
