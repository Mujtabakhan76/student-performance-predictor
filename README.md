# Student Performance Predictor

An AI-powered system that predicts a student's academic performance category — **Excellent, Good, Average, or Poor** — based on attendance, discipline, study habits, and lifestyle behavior, rather than exam scores alone.

## Overview

Traditional performance tracking focuses only on marks. This project takes a behavioral approach, analyzing 18 features across three dimensions to identify patterns that predict academic outcomes:

- **Attendance & Discipline** — attendance percentage, late arrivals, leaves, class participation
- **Study Habits** — daily study hours, self-study time, homework completion, assignment timeliness, revision frequency, library visits, group study
- **Lifestyle & Behavior** — sleep hours, mobile/social media usage, internet usage for study, stress level, motivation level, extracurricular involvement

## Tech Stack

- **Python** — data processing and modeling
- **scikit-learn** — Random Forest Classifier
- **Streamlit** — interactive web application
- **pandas / numpy** — data handling

## Model Performance

- **Algorithm:** Random Forest Classifier (300 trees)
- **Test Accuracy:** ~91%
- **Output:** Predicted category + confidence score + top influencing factors + personalized recommendations

## Project Structure

```
student-performance-predictor/
├── data/
│   ├── generate_dataset.py      # generates the synthetic training dataset
│   └── student_performance.csv  # 3000 student records
├── model/
│   ├── train_model.py           # trains the Random Forest classifier
│   ├── rf_model.pkl
│   ├── label_encoder.pkl
│   └── features.pkl
├── app/
│   └── app.py                   # Streamlit application
└── requirements.txt
```

## Run Locally

```bash
git clone https://github.com/Mujtabakhan76/student-performance-predictor.git
cd student-performance-predictor
python -m venv venv
venv\Scripts\activate          # On Windows
pip install -r requirements.txt
streamlit run app/app.py
```

The app will open automatically at `http://localhost:8501`.

To regenerate the dataset or retrain the model:
```bash
python data/generate_dataset.py
python model/train_model.py
```

## Live Demo

*(https://student-performance-predictor-s57p9my3efvczhfrncpmqs.streamlit.app/)*

## Author

**Ghulam Mujtaba Khan**
Software Engineering Student, University of Engineering and Technology (UET) Mardan

