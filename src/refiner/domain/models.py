"""Núcleo do domínio: tipos puros, sem I/O, sem dependência de provider.

Se algum import de rede, SDK ou banco aparecer neste módulo, a arquitetura
quebrou. Este é o teste mais barato que existe.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class RequirementLabel(StrEnum):
    """Taxonomia de classificação.

    TROQUE pelos rótulos reais do seu mestrado — este enum é placeholder.
    """

    FUNCTIONAL = "functional"
    NON_FUNCTIONAL = "non_functional"
    AMBIGUOUS = "ambiguous"


class PromptStrategy(StrEnum):
    """Estratégias comparadas no experimento."""

    ZERO_SHOT = "zero_shot"
    FEW_SHOT = "few_shot"
    CHAIN_OF_THOUGHT = "chain_of_thought"


class Requirement(BaseModel):
    """Um requisito de software, como entra no pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    gold_label: RequirementLabel | None = None


class Classification(BaseModel):
    """Saída validada do LLM. A fronteira onde texto vira tipo."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: RequirementLabel
    rationale: str = Field(min_length=1, max_length=2000)
    confidence: float = Field(ge=0.0, le=1.0)


class ClassificationResult(BaseModel):
    """Classificação + metadados de execução (custo, modelo, estratégia).

    Custo e latência moram aqui desde o dia 1, não são "instrumentação
    que a gente adiciona depois".
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requirement_id: str
    classification: Classification
    strategy: PromptStrategy
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)

    @property
    def is_correct(self) -> bool | None:
        """Só faz sentido quando há gold label; devolve None se não houver."""
        return None


class MalformedLLMOutput(Exception):
    """O LLM devolveu algo que não satisfaz o contrato.

    Erro de domínio explícito, não `except Exception`. É o que permite
    contar taxa de saída malformada por estratégia — número que você
    vai querer na dissertação.
    """

    def __init__(self, raw: str, reason: str) -> None:
        super().__init__(f"{reason}: {raw[:200]!r}")
        self.raw = raw
        self.reason = reason
