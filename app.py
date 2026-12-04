import os
import re
from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from sklearn.metrics import ConfusionMatrixDisplay

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv", encoding="latin1", usecols=lambda c: c.strip() in {"Event Date", "Event Description", "Degree of Injury"})
df.columns = df.columns.str.strip()
model_new = joblib.load(BASE / "sif_model.pkl")
tfidf_new = joblib.load(BASE / "tfidf_vectorizer.pkl")
accuracy = 0.9607
accuracy_new = 0.94
import re

# Function to clean incident descriptions

def clean_text(text):

    text = text.lower()

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Remove obvious outcome-related words

def remove_leakage(text):

    text = clean_text(text)

    text = re.sub(
        r"\b(killed|kill|killing|died|dead|death|fatal|fatality|fatalities|deceased|nonfatal|nonfatality)\b",
        " ",
        text
    )

    # Remove years
    text = re.sub(r"\b(19|20)\d{2}\b", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def analyze_report(text):

    if not text.strip():
        return "Please enter an incident description.", 0

    cleaned = remove_leakage(text)

    vectorized = tfidf_new.transform([cleaned])

    prediction = model_new.predict(vectorized)[0]

    probability = model_new.predict_proba(vectorized)[0]

    confidence = round(max(probability) * 100, 2)

    if prediction == 1:
        result = "🔴 Fatal Outcome Classification"
    else:
        result = "🟢 Nonfatal Outcome Classification"

    return result, confidence
# Close the previous frontend


# Dashboard charts
def injury_chart():

    counts = df["Degree of Injury"].value_counts()

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=["#ef4444", "#22c55e"],
        startangle=90
    )

    ax.set_title("Injury Distribution")

    plt.tight_layout()

    return fig


def performance_chart():

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.bar(
        ["Original Model", "Improved Model"],
        [accuracy * 100, accuracy_new * 100],
        color=["#3b82f6", "#14b8a6"]
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("NLP Model Comparison")

    plt.tight_layout()

    return fig

print("Dashboard charts ready!")
css = """
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
    font-family: Arial, sans-serif;
}

#header {
    background: linear-gradient(120deg, #0f172a, #1e3a8a);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 20px;
}

#header h1, #header p {
    color: white !important;
}

.stat-card {
    background: #1e293b;
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    border: 1px solid #334155;
    color: white;
}

.stat-card h1 {
    font-size: 38px;
    margin: 10px;
    color: white;
}

.stat-card p {
    color: #94a3b8;
    font-size: 15px;
}

#analyze-btn {
    background: #2563eb !important;
    color: white !important;
    border-radius: 10px;
    min-height: 48px;
    font-weight: bold;
}

#result-box {
    border: 1px solid #3b82f6;
    border-radius: 12px;
    padding: 15px;
}

footer {
    display: none !important;
}
"""

print("Custom styling ready!")
import inspect

# Support different Gradio versions
blocks_options = {"title": "SIFDetect"}
launch_options = {"share": False, "server_name": "0.0.0.0", "server_port": int(os.environ.get("PORT", "7860"))}

theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate"
)

if "css" in inspect.signature(gr.Blocks).parameters:
    blocks_options["css"] = css
    blocks_options["theme"] = theme
else:
    launch_options["css"] = css
    launch_options["theme"] = theme

with gr.Blocks(**blocks_options) as app:

    # Website header
    gr.HTML("""
    <div id="header">
        <h1>🛡️ SIFDetect</h1>
        <p>Intelligent Industrial Safety Analysis System</p>
        <p>NLP Powered • OSHA Dataset • Safety Analytics</p>
    </div>
    """)

    # DASHBOARD TAB
    with gr.Tab("🏠 Dashboard"):

        gr.Markdown("## Industrial Safety Overview")

        with gr.Row():

            gr.HTML(f"""
            <div class="stat-card">
                <p>Total Incident Records</p>
                <h1>{len(df):,}</h1>
                <p>OSHA Dataset</p>
            </div>
            """)

            gr.HTML(f"""
            <div class="stat-card">
                <p>Fatal Incidents</p>
                <h1 style="color:#ef4444;">
                {(df["Degree of Injury"] == "Fatal").sum():,}
                </h1>
                <p>Recorded Fatal Outcomes</p>
            </div>
            """)

            gr.HTML(f"""
            <div class="stat-card">
                <p>Nonfatal Incidents</p>
                <h1 style="color:#22c55e;">
                {(df["Degree of Injury"] == "Nonfatal").sum():,}
                </h1>
                <p>Recorded Nonfatal Outcomes</p>
            </div>
            """)

            gr.HTML(f"""
            <div class="stat-card">
                <p>Improved Model Accuracy</p>
                <h1>{accuracy_new * 100:.2f}%</h1>
                <p>TF-IDF + Logistic Regression</p>
            </div>
            """)

        gr.Markdown("## Safety Analytics")

        with gr.Row():

            gr.Plot(
                value=injury_chart(),
                label="Injury Distribution"
            )

            gr.Plot(
                value=performance_chart(),
                label="Model Comparison"
            )

        gr.Markdown("""
        ### About SIFDetect

        SIFDetect uses Natural Language Processing
        to analyze industrial incident narratives
        and support safety report analysis.
        """)

    # INCIDENT ANALYZER TAB
    with gr.Tab("🔍 Incident Analyzer"):

        gr.Markdown("## Industrial Incident Analysis")

        gr.Markdown(
            "Enter an incident description to analyze "
            "its likely outcome classification."
        )

        with gr.Row():

            with gr.Column(scale=2):

                incident = gr.Textbox(
                    label="Incident Description",
                    placeholder="Describe the workplace incident...",
                    lines=8
                )

                with gr.Row():

                    analyze_btn = gr.Button(
                        "Analyze Incident",
                        variant="primary",
                        elem_id="analyze-btn"
                    )

                    clear_btn = gr.Button("Clear")

            with gr.Column(scale=1):

                gr.Markdown("### Analysis Results")

                result = gr.Textbox(
                    label="Classification",
                    interactive=False,
                    elem_id="result-box"
                )

                confidence = gr.Number(
                    label="Model Confidence (%)",
                    interactive=False
                )

        analyze_btn.click(
            fn=analyze_report,
            inputs=incident,
            outputs=[result, confidence]
        )

        clear_btn.click(
            fn=lambda: ("", "", None),
            outputs=[incident, result, confidence]
        )

        gr.Examples(
            examples=[
                ["A worker fell from a roof without a safety harness."],
                ["An employee suffered a minor cut while handling paper."],
                ["A worker came into contact with a high voltage cable."],
                ["An employee slipped on a wet floor."],
                ["A worker was trapped between heavy machinery."]
            ],
            inputs=incident
        )

        gr.Markdown("""
        **Disclaimer:** Model confidence is not a verified
        probability of injury. This academic prototype
        should not replace professional safety assessment.
        """)

    # MODEL PERFORMANCE TAB
    with gr.Tab("📊 Model Performance"):

        gr.Markdown("## NLP Model Evaluation")

        with gr.Row():

            gr.Number(
                value=round(accuracy * 100, 2),
                label="Original Model Accuracy (%)",
                interactive=False
            )

            gr.Number(
                value=round(accuracy_new * 100, 2),
                label="Improved Model Accuracy (%)",
                interactive=False
            )

        gr.Plot(value=performance_chart())

        gr.Markdown("### Classification Report")

        gr.Textbox(
            value='precision    recall  f1-score   support\n\n    Nonfatal       0.97      0.87      0.92       375\n       Fatal       0.92      0.98      0.95       591\n\n    accuracy                           0.94       966\n   macro avg       0.95      0.93      0.94       966\nweighted avg       0.94      0.94      0.94       966',
            lines=10,
            interactive=False,
            label="Improved Model Metrics"
        )

        gr.Markdown("Confusion matrix is available in the original training notebook. Metrics above are recorded notebook evaluation results, not a new evaluation.")

    # DATASET EXPLORER TAB
    with gr.Tab("📁 Dataset Explorer"):

        gr.Markdown("## OSHA Incident Database")

        gr.Markdown(f"**Total available records:** {len(df)}")

        gr.Dataframe(
            value=df[
                [
                    "Event Date",
                    "Event Description",
                    "Degree of Injury"
                ]
            ].head(100),
            interactive=False
        )

    # ABOUT TAB
    with gr.Tab("ℹ️ About Project"):

        gr.Markdown("""
        # About SIFDetect

        **Project Title:** Serious-Injury Precursor Text Classifier

        **Problem ID:** SIH26165

        **Domain:** Natural Language Processing

        ### Project Objective

        Analyze industrial incident reports using
        Natural Language Processing techniques.

        ### Technologies Used

        - Python
        - Google Colab
        - Pandas and NumPy
        - TF-IDF Vectorization
        - Logistic Regression
        - Matplotlib
        - Gradio
        - Custom CSS

        ### Dataset

        OSHA Accident and Injury Data (2015–2017)

        ### Current Limitations

        The implemented model classifies fatal and
        nonfatal injury outcomes. Verified precursor
        classification and BERT fine-tuning are pending.

        Developed as an academic NLP project.
        """)

if __name__ == "__main__":
    app.launch(**launch_options)
