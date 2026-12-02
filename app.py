import calendar
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Kickstarter Success Predictor', page_icon='🚀')
@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'logreg_pipeline.joblib')

st.title('🚀 Kickstarter Success Predictor')
st.caption('CIS 412 | Team A | Logistic Regression')
st.write('Explore an estimated chance of campaign success before launch.')
options = json.loads((ROOT / 'options.json').read_text())
model = load_model()
goal = st.number_input('Funding goal (USD)', min_value=0.01, value=5000.0, step=100.0)
main = st.selectbox('Main category', sorted(options['categories']))
category = st.selectbox('Category', options['categories'][main])
country = st.selectbox('Country', options['countries'], index=options['countries'].index('US'))
month = st.selectbox('Launch month', list(range(1,13)), format_func=lambda m: calendar.month_name[m])
duration = st.number_input('Campaign duration (days)', min_value=1, max_value=60, value=30)
if st.button('Predict campaign success', type='primary'):
    x = pd.DataFrame([{'usd_goal_real':goal,'category':category,'main_category':main,'country':country,'launch_month':month,'campaign_duration':duration}])
    probability = float(model.predict_proba(x)[0, list(model.classes_).index(1)])
    prediction = int(model.predict(x)[0])
    st.metric('Estimated success probability', f'{probability:.1%}')
    st.write('Predicted outcome: ' + ('Successful' if prediction == 1 else 'Failed'))
    st.progress(probability)
st.warning('Historical data through early 2018 may not reflect current campaigns. Predictions are uncertain, may reflect group biases, and do not guarantee funding. Associations are not causal.')
with st.expander('Model performance and limitations'):
    metrics = pd.read_csv(ROOT / 'member5_test_metrics.csv')
    st.dataframe(metrics[metrics['Model']=='Logistic Regression'], hide_index=True)
    st.write('The model uses six pre-launch predictors and excludes pledged amounts and backer counts. It may miss viable campaigns. Use it for decision support only. No personal information is requested.')
