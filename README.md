# Kickstarter Success Predictor — CIS 412 Team A
Uses the team's fitted Logistic Regression pipeline and six pre-launch features. Input options come from the prepared dataset. The UI limits duration to 1–60 days as a practical design choice.

## Run locally
Use Python 3.11 or 3.12. Install dependencies with `pip install -r requirements.txt`, then run `streamlit run app.py`.

## Deploy
Upload all six files in this folder to the root of a GitHub repository. In Streamlit Community Cloud, select the repository, branch and app.py. Choose Python 3.12 if available. Test the app before sharing the link.

## Data and limitations
Source: https://www.kaggle.com/datasets/kemical/kickstarter-projects (ks-projects-201801.csv). Historical associations do not guarantee success or imply causation. The model is supplied by the team; no retraining is performed here. Test metrics are supplied by Member 5. Validate predictions and full notebook execution before submission.
