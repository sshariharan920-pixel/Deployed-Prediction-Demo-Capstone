# Task 5 – Deployed Prediction Demo Capstone

## Project overview
This capstone provides an interactive Streamlit web app for customer churn prediction. A reviewer can upload a labeled CSV, select the churn target, train a classification pipeline, inspect evaluation metrics, upload new customer rows, and download predictions.

## Repository contents
- `app.py` – Streamlit application and model workflow.
- `requirements.txt` – application dependencies.
- `sample_customer_churn.csv` – small synthetic dataset for testing the app interface.
- `sample_new_customers.csv` – synthetic rows for testing the prediction workflow.

## Run locally
1. Install Python 3.9 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Open the local URL shown in the terminal.

## Test the demo
1. Upload `sample_customer_churn.csv`.
2. Select `Churn` as the target column.
3. Click **Train prediction model**.
4. Upload `sample_new_customers.csv` in the prediction section.
5. Review predictions and download the CSV.

The included data is synthetic and exists only to demonstrate the workflow. Replace it with the approved dataset from Tasks 2–4 for project evaluation. Do not claim the sample metrics represent real customer performance.

## Deploy on Streamlit Community Cloud
1. Push all project files to a public GitHub repository.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Choose **Create app** and select this repository, branch `main`, and file path `app.py`.
4. Click **Deploy** and wait for the app to build.
5. Open the deployed app and test both training and prediction flows.
6. Copy the public Streamlit app URL and submit it as the proof link. You may submit the GitHub repository URL if the task accepts a repository link, but a working deployed app is stronger evidence for this milestone.

## Notes and limitations
- This demo currently supports binary classification.
- The prediction CSV must contain the same feature columns used during training. The target column is not required in the prediction file.
- Common ID columns named `id`, `customerid`, or `customer_id` are excluded from model training.
- This is an educational demonstration, not a production decision system. Review data quality, privacy, bias, and model performance before real-world use.
- Do not upload confidential, sensitive, or personally identifiable customer records to a public repository.
