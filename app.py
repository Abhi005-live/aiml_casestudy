from flask import Flask, render_template, request, jsonify
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import numpy as np

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    df = pd.read_csv(file)

    # Clean data
    df = df.dropna(subset=['YEAR'])
    df_melted = df.melt(id_vars=['YEAR'], var_name='Month', value_name='Rainfall')
    df_melted = df_melted.dropna(subset=['Rainfall'])

    # Month mapping
    month_map = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4,
        'MAY': 5, 'JUN': 6, 'JUL': 7, 'AUG': 8,
        'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }
    df_melted['Month_num'] = df_melted['Month'].map(month_map)
    df_melted = df_melted.dropna(subset=['Month_num'])

    df_melted['Date'] = pd.to_datetime(
        df_melted['YEAR'].astype(int).astype(str) + '-' +
        df_melted['Month_num'].astype(int).astype(str) + '-01',
        errors='coerce'
    )
    df_melted = df_melted.dropna(subset=['Date'])
    df_melted = df_melted.sort_values(by='Date')
    df_melted.set_index('Date', inplace=True)

    # Monthly average rainfall
    ts = df_melted['Rainfall'].resample('M').mean().fillna(method='ffill')

    # Fit ARIMA
    model = ARIMA(ts, order=(2, 1, 2))
    model_fit = model.fit()

    # Forecast next 12 months
    forecast = model_fit.forecast(steps=12)
    forecast.index = pd.date_range(start=ts.index[-1] + pd.DateOffset(months=1), periods=12, freq='M')

    # Prepare JSON response
    results = {
        "months": [d.strftime("%b %Y") for d in forecast.index],
        "values": [round(v, 2) for v in forecast.values.tolist()]
    }

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)
