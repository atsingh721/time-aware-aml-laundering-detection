from __future__ import annotations

import streamlit as st
from components.views import overview

st.set_page_config(page_title="Time-Aware AML Detection", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
    .stApp {background: #f4f7fb; color: #13233a}
    [data-testid="stSidebar"] {background: #0b1730}
    [data-testid="stSidebar"] * {color: #eaf1ff}
    [data-testid="stMetric"] {background: white; border: 1px solid #e2eaf4; padding: 16px; border-radius: 12px}
    h1,h2,h3 {color: #10264a}
    @media (max-width: 700px) { .block-container {padding: 1rem;} }
</style>""", unsafe_allow_html=True)
overview()
