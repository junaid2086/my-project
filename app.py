from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="AI Sentiment Analysis Dashboard")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
model = pipeline(
    "text-classification",
    model="./model",
    tokenizer="./model"
)

class Feedback(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "AI Sentiment Analysis API is running"}

@app.post("/predict")
def predict(feedback: Feedback):
    result = model(feedback.text)[0]

    return {
        "sentiment": result["label"],
        "confidence": round(result["score"] * 100, 2)
    }
