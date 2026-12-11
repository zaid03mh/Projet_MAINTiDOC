"""Prompts versionnés (prompts/*.yaml), clients LLM/VLM (API compatible OpenAI) et budgets d'exécution."""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from maintidoc.config import get_settings


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    system: str
    user: str

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> Prompt:
    data = yaml.safe_load((get_settings().prompts_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    return Prompt(data["name"], str(data["version"]), data["system"], data["user"])


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    """Budgets du prototype : 3 appels MCP, 6 appels LLM, 60 s de traitement automatique."""

    max_mcp: int = field(default_factory=lambda: get_settings().max_mcp_calls)
    max_llm: int = field(default_factory=lambda: get_settings().max_llm_calls)
    max_s: float = field(default_factory=lambda: get_settings().max_processing_s)
    mcp_calls: int = 0
    llm_calls: int = 0
    started: float = field(default_factory=time.monotonic)
    paused_s: float = 0.0  # temps d'attente humaine (exclu du budget)

    def elapsed(self) -> float:
        return time.monotonic() - self.started - self.paused_s

    def check_time(self) -> None:
        if self.elapsed() > self.max_s:
            raise BudgetExceeded(f"budget de temps dépassé ({self.max_s:.0f} s)")

    def use_mcp(self) -> None:
        self.check_time()
        if self.mcp_calls >= self.max_mcp:
            raise BudgetExceeded(f"budget MCP atteint ({self.max_mcp} appels)")
        self.mcp_calls += 1

    def use_llm(self) -> None:
        self.check_time()
        if self.llm_calls >= self.max_llm:
            raise BudgetExceeded(f"budget LLM atteint ({self.max_llm} appels)")
        self.llm_calls += 1

    def as_dict(self) -> dict:
        return {"mcp_calls": self.mcp_calls, "max_mcp": self.max_mcp, "llm_calls": self.llm_calls, "max_llm": self.max_llm,
                "elapsed_s": round(self.elapsed(), 2), "max_s": self.max_s}


@lru_cache(maxsize=1)
def chat_model():
    """ChatOpenAI pointant sur le serveur du modèle (ex. vLLM servant Qwen2.5-VL-7B-Instruct). None si non configuré."""
    s = get_settings()
    if not s.llm_enabled:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=s.llm_model, base_url=s.llm_base_url, api_key=s.llm_api_key.get_secret_value() or "none",
                      temperature=0, timeout=s.llm_timeout_s, max_retries=1, max_tokens=s.llm_max_tokens)


def structured(llm, schema):
    """Sortie structurée Pydantic adaptée au fournisseur.
    DeepSeek ne prend pas en charge response_format=json_schema : on passe alors par l'appel d'outils."""
    s = get_settings()
    method = s.llm_structured_method
    if method == "auto":
        method = "function_calling" if "deepseek" in (s.llm_base_url or "").lower() else "json_schema"
    return llm.with_structured_output(schema, method=method)


def vlm_describe(image, question: str, budget: Budget) -> dict | None:
    """Description structurée d'une photo par le VLM (Qwen2.5-VL-7B-Instruct, poids ouverts)."""
    s = get_settings()
    if not s.vlm_enabled:
        return None
    from openai import OpenAI

    budget.use_llm()
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=85)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    p = load_prompt("vlm_describe")
    client = OpenAI(base_url=s.vlm_base_url, api_key=s.vlm_api_key.get_secret_value() or "none", timeout=s.llm_timeout_s)
    resp = client.chat.completions.create(
        model=s.vlm_model, temperature=0, max_tokens=s.vlm_max_tokens,
        messages=[{"role": "system", "content": p.system},
                  {"role": "user", "content": [{"type": "text", "text": p.user.format(question=question)},
                                               {"type": "image_url", "image_url": {"url": data_uri}}]}],
    )
    txt = resp.choices[0].message.content or "{}"
    txt = txt[txt.find("{"): txt.rfind("}") + 1]
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return None
