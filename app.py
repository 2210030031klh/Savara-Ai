# # app.py
# from fastapi import FastAPI, HTTPException, Query
# from pydantic import BaseModel
# import joblib
# import os

# # -------------------------------
# # Load trained pipeline
# # -------------------------------
# PIPELINE_PATH = "/Users/shashi/Desktop/Savara/baseline_pipeline.joblib"

# if not os.path.exists(PIPELINE_PATH):
#     raise FileNotFoundError(f"{PIPELINE_PATH} not found. Train and save the pipeline first!")

# pipeline = joblib.load(PIPELINE_PATH)

# # Ensure TF-IDF is fitted
# if not hasattr(pipeline.named_steps['tfidf'], 'idf_'):
#     raise ValueError("TF-IDF vectorizer is not fitted. Re-train the pipeline.")

# # Map label IDs to names
# id2label = {0: "negative", 1: "neutral", 2: "positive"}

# # -------------------------------
# # Initialize FastAPI
# # -------------------------------
# app = FastAPI(title="Reply Classification API")

# # -------------------------------
# # Pydantic model for POST input
# # -------------------------------
# class TextInput(BaseModel):
#     text: str

# # -------------------------------
# # Root endpoint
# # -------------------------------
# @app.get("/")
# def root():
#     return {"message": "Reply Classification API is running"}

# # -------------------------------
# # POST endpoint: /predict
# # -------------------------------
# @app.post("/predict")
# def predict_post(data: TextInput):
#     return _predict_logic(data.text)

# # -------------------------------
# # GET endpoint: /predict?text=...
# # -------------------------------
# @app.get("/predict")
# def predict_get(text: str = Query(..., description="Text to classify")):
#     return _predict_logic(text)

# # -------------------------------
# # Shared prediction logic
# # -------------------------------
# def _predict_logic(text: str):
#     text = text.strip()
#     if not text:
#         raise HTTPException(status_code=400, detail="No text provided")
    
#     try:
#         # Predict label
#         label_id = pipeline.predict([text])[0]
#         # Predict probability
#         probs = pipeline.predict_proba([text])[0]
#         confidence = float(max(probs))
#         label_name = id2label.get(label_id, "unknown")
        
#         return {"label": label_name, "confidence": round(confidence, 4)}
    
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib, os

# Load pipeline...
PIPELINE_PATH = "/Users/shashi/Desktop/Savara/baseline_pipeline.joblib"
pipeline = joblib.load(PIPELINE_PATH)
id2label = {0: "negative", 1: "neutral", 2: "positive"}

app = FastAPI(title="Reply Classification API")

class TextInput(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
def home(result: str = ""):
    return f"""
    <html>
        <head><title>Reply Classification</title></head>
        <body>
            <h2>Reply Classification</h2>
            <form action="/predict" method="post">
                <input type="text" name="text" placeholder="Enter text here" style="width:300px;">
                <button type="submit">Classify</button>
            </form>
            <p>{result}</p>
        </body>
    </html>
    """

# Accept form data (from browser)
@app.post("/predict", response_class=HTMLResponse)
def predict_form(text: str = Form(None)):
    if text:
        label_id = pipeline.predict([text])[0]
        confidence = float(max(pipeline.predict_proba([text])[0]))
        label_name = id2label.get(label_id, "unknown")
        result_text = f"Label: {label_name}, Confidence: {round(confidence,4)}"
        return home(result_text)
    return home("Please enter some text!")

# Accept JSON (for Postman)
@app.post("/predict-json")
def predict_json(data: TextInput):
    text = data.text.strip()
    if not text:
        return {"error": "No text provided"}
    label_id = pipeline.predict([text])[0]
    confidence = float(max(pipeline.predict_proba([text])[0]))
    label_name = id2label.get(label_id, "unknown")
    return {"label": label_name, "confidence": round(confidence, 4)}
