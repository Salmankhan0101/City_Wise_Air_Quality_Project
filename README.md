# AQI and Weather

This project uses trained machine learning models to estimate air quality (AQI) for Indian cities.

## What the app does
- **Tomorrow:** choose a city to see tomorrow's predicted AQI and weather.
- **From pollutants:** enter pollutant values to get the AQI.
- **CSV batch:** upload a CSV to get the AQI for many rows.
- **Model info:** see how accurate the model is.
## This a my City_Wise_Prediction_Project_URL

https://citywiseairqualityproject-2bzrqgenv6zg5y6rhplj2j.streamlit.app/

Live data comes from Open-Meteo, which is free and needs no API key.

## Files needed for Streamlit
Keep all of these together in the main folder of your GitHub repository:

| File | Purpose |
|---|---|
| `streamlit_app.py` | The app |
| `features.py` | Prepares data for the model |
| `aqi_model.joblib` | Predicts tomorrow's AQI |
| `aqi_now_model.joblib` | Predicts AQI from pollutant values |
| `requirements.txt` | Python libraries |
| `packages.txt` | System library needed by LightGBM |

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload the files above.
2. Go to share.streamlit.io and sign in with GitHub.
3. Click **Create app** and select your repository.
4. Set the main file path to `streamlit_app.py`.
5. Open **Advanced settings** and choose **Python 3.12**.
6. Click **Deploy**.

## Run on your computer
Use Python 3.12 or newer.
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Training again
Run `train_kaggle.ipynb` on Kaggle or `train_colab.ipynb` on Google Colab with `city_day.csv`, then replace both `.joblib` files. If the new models do not load, match the library versions in `requirements.txt` to the ones used for training.

## Limitations
- Results are estimates, not official AQI readings.
- The training data ends in July 2020.
- Training data came from ground stations, but live data comes from a forecast model, so results can differ.
