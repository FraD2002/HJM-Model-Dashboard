import streamlit as st

from hjm_calc import run_model
from hjm_ui import render_dashboard, sidebar_inputs


@st.cache_data(show_spinner=False)
def run_model_cached(seed, n_simulations, n_timesteps, projection_steps):
    return run_model(seed, n_simulations, n_timesteps, projection_steps)


def main():
    st.set_page_config(page_title="HJM Dashboard", layout="wide")
    st.title("HJM Yield-Curve Dashboard")

    params = sidebar_inputs()
    try:
        with st.spinner("Running HJM calibration and simulation..."):
            results = run_model_cached(**params)
    except Exception as exc:
        st.error(f"Model run failed: {exc}")
        st.stop()

    render_dashboard(results)


if __name__ == "__main__":
    main()
