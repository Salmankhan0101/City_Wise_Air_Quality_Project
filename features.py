"""Training aur API dono yahi code use karte hain, taaki features hamesha same rahein."""
import numpy as np
import pandas as pd

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
LAGS = [1, 2, 3]


def make_features(daily: pd.DataFrame, city_code: int) -> pd.DataFrame:
    """daily: index = roz ki date, columns = POLLUTANTS (ek hi shehar ka).
    Har din ke liye wo features banata hai jo agle din ka AQI predict karne me kaam aate hain."""
    f = pd.DataFrame(index=daily.index)
    for p in POLLUTANTS:
        s = daily[p]
        f[f"{p}_t0"] = s
        for l in LAGS:
            f[f"{p}_lag{l}"] = s.shift(l)
        f[f"{p}_roll7"] = s.rolling(7, min_periods=3).mean()
    f["month"] = daily.index.month
    f["dayofweek"] = daily.index.dayofweek
    f["city_code"] = city_code
    return f


def aqi_bucket(aqi: float) -> str:
    """CPCB (India) ke hisaab se category."""
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"
