README.md
# Reply Classification Project

This project implements a **Reply Classification System** that classifies email replies as `positive`, `neutral`, or `negative`. It includes both a baseline ML pipeline (TF-IDF + Logistic Regression) and a FastAPI web interface for inference.

---

## **Project Structure**

Savara/
├── app.py # FastAPI deployment code
├── notebook.ipynb # ML pipeline, preprocessing, evaluation
├── baseline_pipeline.joblib # Trained baseline model
├── reply_classification_dataset.csv # Dataset of email replies
├── README.md
└── requirements.txt


---

## **Setup Instructions**

1. **Clone repo / Download files**  

2. **Create virtual environment**  
```bash
python -m venv venv_new
source venv_new/bin/activate  # macOS/Linux
venv_new\Scripts\activate     # Windows


Install dependencies

pip install -r requirements.txt


Run the ML pipeline

Open notebook.ipynb in Jupyter Notebook

Preprocess dataset, train baseline pipeline, and save the model

joblib.dump(pipeline, "baseline_pipeline.joblib")


Run FastAPI App

uvicorn app:app --reload


API endpoints:

GET / → API status

GET /predict?text=<your_text> → Predict label & confidence

POST /predict → Accepts JSON {"text": "<your_text>"}

(Optional) Web Interface

Navigate to http://127.0.0.1:8000/ for a simple text input box and button

Enter your reply, submit, and get classification result

Usage Example (Python)
import requests

text = "I am interested in your demo."
response = requests.get(f"http://127.0.0.1:8000/predict?text={text}")
print(response.json())
# Output: {"label": "positive", "confidence": 0.92}
