"""Provider determinístico para testes unitários.

Sem rede, sem chave de API, sem flakiness. É este adaptador que torna
possível rodar a suíte inteira no CI de graça e em segundos — e é o
argumento central do repo: sistema não-determinístico testado de forma
determinística na borda certa.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from refiner.ports.llm import LLMResponse


@dataclass
class RecordedCall:
    """Uma chamada capturada, pra fazer asserção sobre o prompt montado."""

    prompt: str
    temperature: float
    json_schema: dict[str, object] | None


@dataclass
class FakeLLMProvider:
    """Devolve respostas pré-programadas, em ordem, e grava o que recebeu.

    Satisfaz `LLMProvider` estruturalmente — mypy verifica isso no teste,
    sem herança.
    """

    responses: Sequence[str]
    model_name: str = "fake-1"
    input_tokens: int = 100
    output_tokens: int = 40
    latency_ms: float = 1.0
    calls: list[RecordedCall] = field(default_factory=list)
    _cursor: int = 0

    @property
    def model(self) -> str:
        return self.model_name

    async def complete(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            RecordedCall(
                prompt=prompt,
                temperature=temperature,
                json_schema=json_schema,
            )
        )
        if self._cursor >= len(self.responses):
            raise AssertionError(
                f"FakeLLMProvider recebeu {self._cursor + 1} chamadas, "
                f"mas só {len(self.responses)} respostas foram programadas."
            )
        text = self.responses[self._cursor]
        self._cursor += 1
        return LLMResponse(
            text=text,
            model=self.model_name,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            latency_ms=self.latency_ms,
        )


def valid_payload(
    label: str = "functional",
    rationale: str = "Descreve um comportamento observável do sistema.",
    confidence: float = 0.9,
) -> str:
    """Helper pra montar respostas válidas nos testes sem JSON solto no meio."""
    return json.dumps(
        {"label": label, "rationale": rationale, "confidence": confidence}
    )
