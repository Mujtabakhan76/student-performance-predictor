# Student Performance Predictor

AI model that predicts a student's performance category (Excellent / Good / Average / Poor)
based on attendance, discipline, study habits, and lifestyle — not exam marks.

## Folder Structure
```
student-performance-predictor/
├── data/
│   ├── generate_dataset.py      # generates the synthetic dataset
│   └── student_performance.csv  # 3000 synthetic student records (already generated)
├── model/
│   ├── train_model.py           # trains the Random Forest classifier
│   ├── rf_model.pkl             # trained model (already trained)
│   ├── label_encoder.pkl
│   └── features.pkl
├── app/
│   └── app.py                   # Streamlit app (dark navy + gold UI)
└── requirements.txt
```

## Run Locally (Windows)

1. Open the project folder in a terminal (Command Prompt or PowerShell)
2. Create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app/app.py
   ```
5. Browser mein automatically khul jayega: `http://localhost:8501`

> Model already trained hai (`rf_model.pkl` included). Agar dataset regenerate ya model retrain karna ho:
> ```
> python data/generate_dataset.py
> python model/train_model.py
> ```

## Deploy to Streamlit Community Cloud

1. GitHub pe naya repo banayein aur ye poora folder push karein
2. https://share.streamlit.io pe jayein → "New app"
3. Apna GitHub repo select karein
4. **Main file path**: `app/app.py`
5. Deploy pe click karein — 2-3 minute mein live ho jayega

## Model Info
- Algorithm: Random Forest Classifier (300 trees)
- Test Accuracy: ~90.7%
- Features: 18 behavioral, academic & lifestyle indicators
- Output: Category + Confidence % + Key influencing factors + Personalized notes
