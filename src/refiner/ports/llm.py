"""Porta de saída para modelos de linguagem.

O domínio depende deste Protocol. Gemini, OpenAI e o fake determinístico
são adaptadores intercambiáveis que o satisfazem estruturalmente — nenhum
deles precisa herdar de nada.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LLMResponse(BaseModel):
    """Resposta crua do provider. Texto ainda não validado, de propósito."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)


@runtime_checkable
class LLMProvider(Protocol):
    """Contrato mínimo que todo provider precisa cumprir."""

    @property
    def model(self) -> str:
        """Identificador do modelo, ex.: 'gemini-2.5-flash'."""
        ...

    async def complete(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        """Executa uma completion.

        `json_schema` existe porque saída estruturada é responsabilidade do
        provider (responseSchema no Gemini, response_format no OpenAI) —
        não de um regex no parser.
        """
        ...
