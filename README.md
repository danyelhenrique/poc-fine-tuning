# Classificação de chamados: regra, modelo leve, LLM e LoRA

Compara abordagens antes de decidir se o fine-tuning vale o custo.

```mermaid
flowchart LR
  D[Dataset com ruído] --> R[Regra]
  D --> T[TF-IDF + regressão logística]
  D --> L[LLM zero-shot]
  D --> F[LoRA]
  R & T & L --> AV[Relatório]
  T --> API[FastAPI]
```

## Funcionalidades

- Dataset sintético balanceado e reprodutível
- Acurácia, F1 macro, tempo e matriz de confusão em [RELATORIO.md](RELATORIO.md)
- API de classificação com marcação para revisão
- Script LoRA com MLflow e Hugging Face

## Como rodar

Variáveis em [.env.example](.env.example). A IA usa qualquer API compatível com OpenAI (Ollama: `LLM_BASE_URL=http://localhost:11434/v1`).

```bash
pip install -r requirements.txt
pytest
python evaluate.py
uvicorn serve:app
# treino: pip install -r requirements-train.txt && python dataset.py && python train_lora.py
```

## Tela (React)

```bash
uvicorn serve:app
cd web && npm install && npm run dev   # http://localhost:5173
```

## Plataformas conectadas

- **Databricks**: `python from_databricks.py` gera o dataset a partir de uma golden table
- **Azure AI Foundry ou APIM para o LLM**: basta ajustar `LLM_BASE_URL` e `APIM_SUBSCRIPTION_KEY`

Os conectores de Azure, Microsoft Graph e Databricks estão prontos para receber credenciais e **não foram testados contra os serviços reais**.

## Limites

O treino LoRA não foi executado. O dataset vem de poucas frases-base, repetidas no treino e na validação, por isso o TF-IDF acerta 100%. O número não representa dados reais.
