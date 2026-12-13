from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "marketing_campaign.csv", sep=";")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "customer_personality_kmeans.joblib")
obj = load_model()
features = obj["features"]
st.set_page_config(page_title="Customer Personality", page_icon="🛍️")
st.title("Customer Personality Analysis")
st.write("Musteri alisveris ve kampanya bilgileriyle musteri segmentini tahmin et.")
with st.form("customer"):
    cols = st.columns(2)
    row = {}
    for i, name in enumerate(features):
        with cols[i % 2]:
            row[name] = st.number_input(name.replace("_", " "), value=float(DATA[name].median()))
    submit = st.form_submit_button("Segmenti bul", type="primary")
if submit:
    X = pd.DataFrame([row], columns=features)
    X = obj["imputer"].transform(X)
    X = obj["scaler"].transform(X)
    cluster = int(obj["kmeans"].predict(X)[0])
    st.success(f"Musteri segmenti: Kume {cluster}")
    DATA["Cluster"] = obj["kmeans"].predict(obj["scaler"].transform(obj["imputer"].transform(DATA[features])))
    st.write("Segmentteki ortalama gelir ve harcama:")
    st.dataframe(DATA.loc[DATA.Cluster == cluster, features].mean().round(1).to_frame("Ortalama"), use_container_width=True)
with st.expander("Verideki segment dagilimi"):
    X = obj["imputer"].transform(DATA[features])
    st.bar_chart(pd.Series(obj["kmeans"].predict(obj["scaler"].transform(X))).value_counts().sort_index())

