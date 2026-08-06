from __future__ import annotations

import pytest

from refiner.adapters.fake import FakeLLMProvider, valid_payload
from refiner.domain.models import (
    MalformedLLMOutput,
    PromptStrategy,
    Requirement,
    RequirementLabel,
)
from refiner.ports.llm import LLMProvider
from refiner.services.classifier import RequirementClassifier


@pytest.fixture
def requirement() -> Requirement:
    return Requirement(
        id="REQ-001",
        text="O sistema deve enviar e-mail de confirmação após o cadastro.",
        gold_label=RequirementLabel.FUNCTIONAL,
    )


def test_fake_satisfies_the_port() -> None:
    """O fake cumpre o contrato sem herdar de nada. Se este teste quebrar,
    a porta mudou e os adaptadores reais também vão quebrar."""
    provider: LLMProvider = FakeLLMProvider(responses=[valid_payload()])
    assert isinstance(provider, LLMProvider)


@pytest.mark.asyncio
async def test_classifica_e_registra_custo(requirement: Requirement) -> None:
    provider = FakeLLMProvider(responses=[valid_payload(label="functional")])
    classifier = RequirementClassifier(provider)

    result = await classifier.classify(requirement)

    assert result.requirement_id == "REQ-001"
    assert result.classification.label is RequirementLabel.FUNCTIONAL
    assert result.input_tokens == 100
    assert result.model == "fake-1"


@pytest.mark.asyncio
async def test_estrategia_muda_o_prompt(requirement: Requirement) -> None:
    provider = FakeLLMProvider(responses=[valid_payload()])
    classifier = RequirementClassifier(
        provider, strategy=PromptStrategy.CHAIN_OF_THOUGHT
    )

    await classifier.classify(requirement)

    assert "passo a passo" in provider.calls[0].prompt
    assert provider.calls[0].temperature == 0.0
    assert provider.calls[0].json_schema is not None


@pytest.mark.asyncio
async def test_json_quebrado_vira_erro_de_dominio(requirement: Requirement) -> None:
    provider = FakeLLMProvider(responses=["Claro! Aqui está: {label: functional"])
    classifier = RequirementClassifier(provider)

    with pytest.raises(MalformedLLMOutput) as exc:
        await classifier.classify(requirement)

    assert exc.value.reason == "JSON inválido"


@pytest.mark.asyncio
async def test_schema_invalido_vira_erro_de_dominio(requirement: Requirement) -> None:
    provider = FakeLLMProvider(responses=['{"label": "talvez", "confidence": 3}'])
    classifier = RequirementClassifier(provider)

    with pytest.raises(MalformedLLMOutput) as exc:
        await classifier.classify(requirement)

    assert exc.value.reason == "schema inválido"
