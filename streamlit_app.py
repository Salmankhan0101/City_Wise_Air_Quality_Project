"""AQI and weather app for Streamlit. Run: streamlit run streamlit_app.py"""
from datetime import date
from pathlib import Path
import joblib, numpy as np, pandas as pd, requests, streamlit as st
from features import make_features, POLLUTANTS, aqi_bucket

BASE = Path(__file__).parent
CITIES = {
    "Ahmedabad": (23.0225, 72.5714), "Aizawl": (23.7271, 92.7176), "Amaravati": (16.5131, 80.5160),
    "Amritsar": (31.6340, 74.8723), "Bengaluru": (12.9716, 77.5946), "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8167, 83.9167), "Chandigarh": (30.7333, 76.7794), "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558), "Delhi": (28.6139, 77.2090), "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266), "Guwahati": (26.1445, 91.7362), "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873), "Jorapokhar": (23.7000, 86.4167), "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639), "Lucknow": (26.8467, 80.9462), "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376), "Shillong": (25.5788, 91.8933), "Talcher": (20.9500, 85.2167),
    "Thiruvananthapuram": (8.5241, 76.9366), "Visakhapatnam": (17.6868, 83.2185),
}
NAMES = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "NO2",
         "sulphur_dioxide": "SO2", "carbon_monoxide": "CO", "ozone": "O3"}

st.set_page_config(page_title="AQI and Weather", page_icon="🌫️")


@st.cache_resource
def load(name):
    return joblib.load(BASE / name)


@st.cache_data(ttl=600)
def get_json(url, params):
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def tomorrow(city):
    bundle = load("aqi_model.joblib")
    lat, lon = CITIES[city]
    h = pd.DataFrame(get_json("https://air-quality-api.open-meteo.com/v1/air-quality", {
        "latitude": lat, "longitude": lon, "timezone": "auto", "past_days": 8,
        "forecast_days": 1, "hourly": ",".join(NAMES)})["hourly"])
    h = h.set_index(pd.to_datetime(h.pop("time"))).rename(columns=NAMES)
    h = h.apply(pd.to_numeric, errors="coerce")
    h["CO"] /= 1000  # model uses mg/m3
    daily = h[POLLUTANTS].resample("D").mean().dropna(how="all")
    if len(daily) < 4:
        raise ValueError("Not enough live data for this city.")
    x = make_features(daily, bundle["city_to_code"][city]).iloc[[-1]][bundle["features"]]
    aqi = max(0.0, float(bundle["model"].predict(x)[0]))
    w = get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 2,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"})["daily"]
    return aqi, {k: v[1] for k, v in w.items()}


def predict_now(table, codes, months):
    now = load("aqi_now_model.joblib")
    x = table.copy()
    x["city_code"], x["month"] = codes, months
    return np.clip(now["model"].predict(x[now["features"]]), 0, 500)


st.title("AQI and weather")
now = load("aqi_now_model.joblib")
t0, t1, t2, t3, t4 = st.tabs(["Live now", "Tomorrow", "From pollutants", "CSV batch", "Model info"])

with t0:
    lc = st.selectbox("City", sorted(now["city_to_code"]), index=sorted(now["city_to_code"]).index("Delhi"), key="live")
    try:
        lat, lon = CITIES[lc]
        cur = get_json("https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": lat, "longitude": lon, "timezone": "auto", "current": ",".join(NAMES)})["current"]
        live = {p: cur[k] / (1000 if p == "CO" else 1) for k, p in NAMES.items() if cur.get(k) is not None}
        if not live:
            st.warning("No live data for this city right now.")
        else:
            row = {p: live.get(p, v["median"]) for p, v in now["pollutants"].items()}
            a = float(predict_now(pd.DataFrame([row]), now["city_to_code"][lc], int(cur["time"][5:7]))[0])
            st.metric("Estimated AQI now", round(a))
            st.subheader(aqi_bucket(a))
            st.caption(f"Data time: {cur['time'].replace('T', ' ')} (local). Pollutants without live data use typical values.")
            st.dataframe(pd.DataFrame([{"Pollutant": p, "Value": round(row[p], 2), "Unit": v["unit"],
                                        "Source": "Live" if p in live else "Typical"}
                                       for p, v in now["pollutants"].items()]), hide_index=True)
    except requests.RequestException:
        st.error("Could not get live data. Try again in a while.")
    if st.button("Refresh live data"):
        get_json.clear()
        st.rerun()

with t1:
    city = st.selectbox("City", sorted(CITIES), index=sorted(CITIES).index("Delhi"))
    if st.button("Show tomorrow's forecast", type="primary"):
        try:
            aqi, w = tomorrow(city)
            st.metric(f"Predicted AQI on {w['time']}", round(aqi))
            st.subheader(aqi_bucket(aqi))
            a, b, c = st.columns(3)
            a.metric("Max temp", f"{w['temperature_2m_max']} °C")
            b.metric("Min temp", f"{w['temperature_2m_min']} °C")
            c.metric("Rain chance", f"{w['precipitation_probability_max']}%")
            st.caption("This is an estimate, not an official AQI reading.")
        except (requests.RequestException, ValueError) as e:
            st.error(f"Could not get live data. Try again in a while. ({e})")

with t2:
    with st.form("manual"):
        c2 = st.selectbox("City", sorted(now["city_to_code"]))
        day = st.date_input("Date", date.today())
        cols = st.columns(3)
        vals = {p: cols[i % 3].number_input(f"{p} ({v['unit']})", min_value=0.0, value=float(v["median"]))
                for i, (p, v) in enumerate(now["pollutants"].items())}
        if st.form_submit_button("Predict AQI"):
            a = float(predict_now(pd.DataFrame([vals]), now["city_to_code"][c2], day.month)[0])
            st.metric("Predicted AQI", round(a))
            st.subheader(aqi_bucket(a))

with t3:
    f = st.file_uploader("CSV with a City column (Date and pollutant columns are optional)", type="csv")
    if f:
        try:
            df = pd.read_csv(f)
            low = {str(c).strip().lower().replace("_", "."): c for c in df.columns}
            canon = {c.lower(): c for c in now["city_to_code"]}
            codes = df[low["city"]].astype(str).str.strip().str.lower().map(canon).map(now["city_to_code"])
            table = pd.DataFrame(index=df.index)
            for p in now["pollutants"]:
                src = low.get(p.lower()) or (low.get("pm25") if p == "PM2.5" else None)
                table[p] = pd.to_numeric(df[src], errors="coerce").clip(lower=0) if src else np.nan
            dates = pd.to_datetime(df[low["date"]], errors="coerce") if "date" in low else pd.Series(pd.NaT, index=df.index)
            months = dates.dt.month.fillna(date.today().month).astype(int)
            ok = codes.notna()
            df["predicted_aqi"] = np.nan
            if ok.any():
                df.loc[ok, "predicted_aqi"] = predict_now(table[ok], codes[ok].astype(int), months[ok]).round()
            df["category"] = df["predicted_aqi"].map(aqi_bucket, na_action="ignore")
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False), "predictions.csv")
        except KeyError:
            st.error("The CSV needs a City column.")
        except (ValueError, pd.errors.ParserError):
            st.error("Could not read this CSV file.")

with t4:
    m = now["metrics"]
    a, b, c = st.columns(3)
    a.metric("R²", f"{m['r2']:.3f}")
    b.metric("RMSE", f"{m['rmse']:.1f}")
    c.metric("Average error", f"{m['mae']:.1f}")
    st.bar_chart(pd.Series(now["importance"], name="importance"))
