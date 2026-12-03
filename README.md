# 🛡️ SIFDetect – Intelligent Industrial Safety Analysis System

## 📌 Project Overview

SIFDetect is a Natural Language Processing (NLP) based industrial safety analysis system designed to analyze workplace incident reports and classify reported injury outcomes as fatal or nonfatal using machine learning.

The project aims to support industrial safety analysis through automated text classification, data visualization, and interactive incident analysis.

## 🎯 Project Objectives

- Analyze industrial accident reports using NLP.
- Classify fatal and nonfatal injury outcomes.
- Automate incident report analysis.
- Visualize industrial safety statistics.
- Explore serious injury and fatality (SIF) precursors.

## 🚀 Key Features

- Interactive safety dashboard
- Industrial incident analyzer
- Fatal and nonfatal outcome classification
- Model confidence score
- Model performance comparison
- Dataset explorer
- Interactive charts and visualizations
- User-friendly Gradio interface

## 🛠️ Technologies Used

- Python
- Natural Language Processing (NLP)
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Pandas
- NumPy
- Matplotlib
- Gradio
- Google Colab
- Joblib

## 📊 Dataset Information

The project uses OSHA industrial incident reports.

| Parameter | Value |
|---|---:|
| Total Incident Records | 4,847 |
| Fatal Incidents | 2,964 |
| Nonfatal Incidents | 1,883 |
| Reported Model Accuracy | 94.00% |

## 🧠 Machine Learning Model

The system uses TF-IDF Vectorization combined with Logistic Regression.

TF-IDF converts textual incident descriptions into numerical features, while Logistic Regression classifies the reported injury outcomes.

## ⚙️ System Workflow

1. Industrial incident report input
2. Text preprocessing
3. TF-IDF feature extraction
4. Logistic Regression classification
5. Outcome prediction
6. Confidence score generation
7. Result visualization

## 📁 Project Files

- `SIFDetect_NLP_Project.ipynb` – Main project notebook
- `sif_model.pkl` – Trained machine learning model
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer
- OSHA Dataset – Industrial incident records
- `sif_verification (1).csv` – Draft SIF precursor annotation dataset

## 💻 How to Run

1. Download or clone this repository.
2. Open Google Colab.
3. Upload the Jupyter Notebook.
4. Upload the required dataset files.
5. Execute the notebook cells sequentially.
6. Open the generated Gradio application link.

## 🔮 Future Scope

- Human verification of SIF precursor annotations
- Dedicated SIF precursor detection model
- Integration with real-time industrial safety systems
- Advanced NLP models such as BERT
- Automated safety recommendations
- Permanent cloud deployment

## ⚠️ Current Limitations

The current system classifies reported fatal and nonfatal injury outcomes. SIF precursor annotations require further human verification before a reliable precursor detection model can be developed.

This project is an academic prototype and is not intended to replace professional industrial safety assessments.

## 🎓 Project Domain

Artificial Intelligence | Machine Learning | Natural Language Processing | Industrial Safety
