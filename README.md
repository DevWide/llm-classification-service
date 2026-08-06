# Requirements LLM Refiner

Serviço de classificação de requisitos de software com LLM — construído para
ser **testável, reprodutível e barato de rodar**.

> Status: Semana 1 de 4 — núcleo tipado e CI verde. Adaptadores reais,
> cache e gate de regressão de métrica entram nas semanas 2–4.

---

## 1. Que problema isso resolve

Classificar requisitos com LLM é fácil de demonstrar em notebook e difícil de
manter em produção: a saída é não-determinística, o custo é invisível e uma
mudança de prompt pode degradar a qualidade sem quebrar nenhum teste.

Este repositório trata a classificação como um serviço de software: contratos
explícitos, saída validada na fronteira e falhas do modelo tratadas como erro
de domínio nomeado, não como exceção genérica.

## 2. Como eu sei que funciona

- **Provider atrás de um `Protocol`.** O domínio não conhece Gemini nem OpenAI.
  Nos testes entra um adaptador determinístico — a suíte roda sem rede, sem
  chave de API e sem flakiness.
- **`mypy --strict` no CI.** Todo o código, incluindo os testes.
- **Saída malformada é medida, não escondida.** `MalformedLLMOutput` distingue
  JSON inválido de schema inválido, o que permite comparar taxa de falha entre
  estratégias de prompt.
- *(Semana 4)* **Gate de regressão de métrica.** Golden set versionado; se o
  macro-F1 cair acima de um delta contra o baseline, o build falha.

## 3. Quanto custa rodar

Tokens de entrada, tokens de saída e latência são campos de primeira classe em
`ClassificationResult` desde o primeiro commit — não instrumentação adicionada
depois. A suíte de testes custa **US$ 0,00**, porque nenhum teste unitário toca
a rede.

---

## Arquitetura

```
src/refiner/
  domain/     # Pydantic puro, zero I/O. Se aparecer import de SDK aqui, algo quebrou.
  ports/      # Protocol LLMProvider — o contrato
  adapters/   # fake.py (hoje) | gemini.py, openai.py (semana 2)
  services/   # casos de uso: prompt -> provider -> validação -> resultado
tests/unit/   # roda offline, em segundos
```

Dependências apontam para dentro: `adapters` e `services` conhecem `domain`;
`domain` não conhece ninguém.

## Rodando

```bash
uv sync --all-groups
uv run ruff check .
uv run mypy --strict src tests
uv run pytest -q
```

## Roadmap

| Semana | Entrega |
|--------|---------|
| 1 ✅ | Domínio tipado, porta, fake provider, CI verde |
| 2 | Adaptadores Gemini/OpenAI async, cache em disco por `hash(prompt+modelo+temp)`, testes de contrato marcados `@slow` |
| 3 | FastAPI, execução assíncrona de experimento, persistência, Docker |
| 4 | Golden set, macro-F1 e Kappa com intervalo de confiança por bootstrap, gate de regressão no CI |
