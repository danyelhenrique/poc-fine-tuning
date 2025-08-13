from fastapi import FastAPI
from pydantic import BaseModel, Field

from classifier import train_classifier

app = FastAPI(title="Classificador de chamados")
model = train_classifier()


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=500)


@app.post("/classify")
def classify(t: Ticket):
    probs = dict(zip(model.classes_, model.predict_proba([t.text])[0].round(3).tolist()))
    label = max(probs, key=probs.get)
    return {"label": label, "probabilidades": probs, "revisar": probs[label] < 0.6}
