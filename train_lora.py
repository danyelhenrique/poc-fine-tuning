"""Fine-tuning com LoRA. Requer: pip install torch transformers peft datasets (GPU recomendada)."""
import os

from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

BASE = "neuralmind/bert-base-portuguese-cased"
LABELS = ["cobranca", "acesso", "erro"]

tokenizer = AutoTokenizer.from_pretrained(BASE)
data = load_dataset("json", data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"})
data = data.map(lambda r: {**tokenizer(r["text"], truncation=True), "labels": LABELS.index(r["label"])}, remove_columns=["text", "label"])

model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(LABELS))
model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1))

trainer = Trainer(
    model=model,
    args=TrainingArguments("out", num_train_epochs=3, per_device_train_batch_size=16, report_to=["mlflow"] if os.getenv("MLFLOW_TRACKING_URI") else []),
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    data_collator=DataCollatorWithPadding(tokenizer),
)
trainer.train()
if os.getenv("HF_REPO"):  # publica no Hugging Face (requer HF_TOKEN)
    model.push_to_hub(os.environ["HF_REPO"], private=True)
predictions = trainer.predict(data["validation"])
print("acurácia:", (predictions.predictions.argmax(1) == predictions.label_ids).mean())
