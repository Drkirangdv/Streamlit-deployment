# End-to-End ML App: Customer Churn Prediction

This project is a complete machine learning application using a generated sample dataset, scikit-learn training pipeline, Streamlit interface, and Docker deployment.

## What It Does

- Generates a realistic customer churn dataset.
- Trains a classification model with preprocessing and evaluation metrics.
- Saves the trained model and metrics.
- Serves predictions through a Streamlit web app.
- Supports single-customer prediction and CSV batch prediction.
- Runs locally or inside Docker.

## Project Structure

```text
.
├── app.py
├── train_model.py
├── Dockerfile
├── requirements.txt
├── data/
│   └── customer_churn_sample.csv
├── models/
│   ├── churn_model.joblib
│   └── metrics.json
└── scripts/
    └── generate_sample_data.py
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the sample file:

```bash
python scripts/generate_sample_data.py --rows 2000 --output data/customer_churn_sample.csv
```

Train the model:

```bash
python train_model.py --data data/customer_churn_sample.csv --model-dir models
```

Start Streamlit:

```bash
streamlit run app.py
```

## Deploy With Docker

Build the image:

```bash
docker build -t churn-streamlit-app .
```

Run the container:

```bash
docker run -p 8501:8501 churn-streamlit-app
```

Open:

```text
http://localhost:8501
```

## Batch Prediction Format

Upload a CSV with the same feature columns as `data/customer_churn_sample.csv`, excluding the `churn` target column. The app will add:

- `churn_prediction`
- `churn_probability`

