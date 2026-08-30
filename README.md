# AI Sentiment Analytics

## Developed by Junaid Ibrar

An AI-powered sentiment analysis system that analyzes customer feedback and predicts whether the sentiment is Positive, Negative, or Neutral.

## Features

- AI-based sentiment classification
- Positive, Negative, and Neutral predictions
- Confidence score for every prediction
- Interactive analytics dashboard
- Modern dark-themed UI
- Animated dashboard components
- FastAPI backend
- Responsive frontend
- Customer feedback analysis

## Project Architecture

Customer Feedback  
↓  
Frontend Dashboard  
↓  
FastAPI Backend  
↓  
AI Sentiment Model  
↓  
Sentiment + Confidence  
↓  
Dashboard Analytics

## Project Structure

```text
Task_28_Capstone/
│
├── frontend/
│   ├── index.html
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── model/
│   └── Trained AI model
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── validation.csv
│   ├── train_processed.csv
│   ├── test_processed.csv
│   └── validation_processed.csv
│
├── app.py
├── test_model.py
├── evaluate_model.py
└── README.md

Machine Learning Model
The system uses a trained text-classification model to analyze customer feedback.

For every input, the model produces:

Sentiment label
Confidence score
Supported sentiment categories:

Positive
Negative
Neutral
Backend
The backend is developed using FastAPI.

Main API endpoint:

POST /predict

Example request:

{
  "text": "I really love this product!"
}

Example response:

{
  "sentiment": "Positive",
  "confidence": 98.99
}

Frontend
The frontend provides a professional dashboard where users can:

Enter customer feedback.
Submit feedback for analysis.
View the predicted sentiment.
View prediction confidence.
Track total analyses.
Track positive, negative, and neutral results.
View sentiment distribution using animated bars.
Dataset
The project contains training, testing, and validation datasets.

Main files:

data/train.csv
data/test.csv
data/validation.csv

Processed datasets are also included.

Testing
The application was tested with positive, negative, and neutral customer feedback.

Example positive feedback:

I absolutely love this product, it is amazing!

Example negative feedback:

I hate this product, it is terrible!

Example neutral feedback:

The product arrived yesterday and the package was blue.

The frontend successfully communicates with the FastAPI backend and displays the model prediction and confidence score.

Running the Project
Start Backend
From the project root:

source venv/bin/activate
uvicorn app:app --reload

Backend:

http://127.0.0.1:8000

Start Frontend
Open another terminal:

cd frontend
python3 -m http.server 3002

Then open:

http://127.0.0.1:3002

Dashboard
The dashboard includes:

Modern dark interface
Gradient design
Animated cards
Sentiment statistics
Confidence display
Sentiment distribution
Responsive design
Junaid Ibrar branding
Developer
Junaid Ibrar

AI Sentiment Analytics — Capstone Project

Project Status
Model: Completed
Backend API: Completed
Frontend Dashboard: Completed
Sentiment Prediction: Completed
Confidence Scoring: Completed
Analytics Dashboard: Completed
End-to-End Testing: Completed
Documentation: Completed
License
This project was developed as an academic capstone project.

