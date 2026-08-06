"""Caso de uso: classificar um requisito com uma estratégia de prompt.

Depende do Protocol, nunca de um SDK. Toda a validação acontece aqui,
na fronteira entre texto e tipo.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from refiner.domain.models import (
    Classification,
    ClassificationResult,
    MalformedLLMOutput,
    PromptStrategy,
    Requirement,
)
from refiner.ports.llm import LLMProvider

_INSTRUCTIONS: dict[PromptStrategy, str] = {
    PromptStrategy.ZERO_SHOT: (
        "Classifique o requisito abaixo. Responda apenas com JSON."
    ),
    PromptStrategy.FEW_SHOT: (
        "Classifique o requisito abaixo seguindo os exemplos. Responda apenas com JSON."
    ),
    PromptStrategy.CHAIN_OF_THOUGHT: (
        "Raciocine passo a passo internamente e então classifique o requisito. "
        "Responda apenas com JSON, sem expor o raciocínio fora do campo "
        "'rationale'."
    ),
}


class RequirementClassifier:
    """Orquestra prompt -> provider -> validação -> resultado tipado."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        strategy: PromptStrategy = PromptStrategy.ZERO_SHOT,
        temperature: float = 0.0,
    ) -> None:
        self._provider = provider
        self._strategy = strategy
        self._temperature = temperature

    def build_prompt(self, requirement: Requirement) -> str:
        """Público de propósito: o prompt é artefato testável, não string
        escondida dentro de um método de 60 linhas."""
        return f"{_INSTRUCTIONS[self._strategy]}\n\nREQUISITO:\n{requirement.text}"

    async def classify(self, requirement: Requirement) -> ClassificationResult:
        response = await self._provider.complete(
            self.build_prompt(requirement),
            temperature=self._temperature,
            json_schema=Classification.model_json_schema(),
        )

        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise MalformedLLMOutput(response.text, "JSON inválido") from exc

        try:
            classification = Classification.model_validate(payload)
        except ValidationError as exc:
            raise MalformedLLMOutput(response.text, "schema inválido") from exc

        return ClassificationResult(
            requirement_id=requirement.id,
            classification=classification,
            strategy=self._strategy,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )
