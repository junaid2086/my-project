import { useState } from "react";
import "./App.css";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);

  const analyzeSentiment = async () => {
    if (!text.trim()) return;

    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
    });

    const data = await response.json();
    setResult(data);
  };

  return (
    <div className="container">
      <h1>AI Sentiment Analysis</h1>
      <p>Customer Feedback Analytics Dashboard</p>

      <textarea
        placeholder="Enter customer feedback..."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />

      <button onClick={analyzeSentiment}>
        Analyze Sentiment
      </button>

      {result && (
        <div className="result">
          <h2>{result.sentiment}</h2>
          <p>Confidence: {result.confidence}%</p>
        </div>
      )}
    </div>
  );
}

export default App;
