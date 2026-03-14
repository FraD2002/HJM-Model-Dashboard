import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def sidebar_inputs():
    with st.sidebar:
        st.header("Run Settings")
        return {
            "seed": int(st.number_input("Random Seed", value=0, step=1)),
            "n_simulations": int(st.number_input("Monte Carlo Paths", 10, 10000, 500, 10)),
            "n_timesteps": int(st.number_input("Caplet Timesteps", 10, 500, 50, 5)),
            "projection_steps": int(st.number_input("Projection Steps", 50, 3000, 500, 50)),
        }


def _line(y, x=None, title="", xlabel="", ylabel="", marker=None, figsize=(12, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(y, marker=marker) if x is None else ax.plot(x, y, marker=marker)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.2)
    return fig


def _scatter(x, y, title="", xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(x, y, alpha=0.7, s=16)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.2)
    return fig


def _show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _show_line(*args, **kwargs):
    _show(_line(*args, **kwargs))


def render_dashboard(results):
    tabs = st.tabs(
        [
            "1) Historical Data",
            "2) PCA & Volatility",
            "3) Drift & Spot",
            "4) Forward Simulation",
            "5) Caplet Pricing",
        ]
    )

    with tabs[0]:
        st.subheader("Input Data")
        st.dataframe(results["dataframe"], width="stretch")
        c1, c2 = st.columns(2)
        c1.metric("Rows", f"{results['hist_rates'].shape[0]}")
        c2.metric("Tenors", f"{results['hist_rates'].shape[1]}")
        _show_line(results["hist_rates"], title=r"Historical $f(t,\tau)$ by time", xlabel=r"Time $t$", ylabel="Rate")
        _show_line(
            results["hist_rates"].T,
            x=results["tenors"],
            title=r"Historical $f(t,\tau)$ by tenor",
            xlabel=r"Tenor $\tau$",
            ylabel="Rate",
        )
        _show_line(results["diff_rates"], title=r"Differenced rates $df(t,\tau)$", xlabel=r"Time $t$", ylabel=r"$df$")

    with tabs[1]:
        st.subheader("PCA and Fitted Volatility")
        st.write("Sigma shape:", results["sigma"].shape)
        st.dataframe(pd.DataFrame({"eigenvalue": results["eigval"]}), width="stretch", height=240)
        _show_line(results["princ_comp"], title="Principal Eigenvectors", xlabel="Tenor Index", ylabel="Value", marker=".")
        _show_line(results["vols"], title="Discretized Volatilities", xlabel="Tenor Index", ylabel=r"Volatility $\sigma$", marker=".")

        n_factors = len(results["fitted_vols"])
        fig, axes = plt.subplots(1, n_factors, figsize=(16, 4))
        for i, ax in enumerate(np.atleast_1d(axes)):
            ax.plot(results["tenors"], results["vols"][:, i], marker=".", label="Discretized")
            ax.plot(
                results["tenors"],
                np.polyval(results["fitted_vols"][i], results["tenors"]),
                label="Fitted",
            )
            ax.set(title=f"Factor {i + 1}", xlabel=r"Tenor $\tau$")
            ax.grid(alpha=0.2)
            ax.legend()
        _show(fig)

    with tabs[2]:
        st.subheader("Volatility Grid, Drift, and Spot Curve")
        _show_line(
            results["mc_vols"],
            x=results["mc_tenors"],
            title="Volatilities on MC Tenor Grid",
            xlabel=r"Tenor $\tau$",
            ylabel=r"Volatility $\sigma$",
            marker=".",
        )
        _show_line(results["mc_drift"], title="Risk-Neutral Drift", xlabel="Tenor Index", ylabel="Drift", marker=".")
        _show_line(
            results["curve_spot"],
            x=results["mc_tenors"],
            title="Today's Instantaneous Forward Curve",
            xlabel="T",
            ylabel=r"$f(t_0,T)$",
            marker=".",
        )

    with tabs[3]:
        st.subheader("Forward-Rate Simulation")
        _show_line(
            results["proj_rates"],
            x=results["proj_timeline"],
            title=r"Simulated $f(t,\tau)$ by time",
            xlabel=r"Time $t$",
            ylabel=r"Rate $f(t,\tau)$",
        )
        _show_line(
            results["proj_rates"].T,
            x=results["mc_tenors"],
            title=r"Simulated $f(t,\tau)$ by tenor",
            xlabel=r"Tenor $\tau$",
            ylabel=r"Rate $f(t,\tau)$",
        )

    with tabs[4]:
        st.subheader("Caplet Pricing")
        st.metric("Final PV", f"{results['final_value']:.6f}")
        if results["representative_curve_fwd"] is not None:
            _show_line(
                results["representative_curve_fwd"],
                x=results["mc_tenors"],
                title="Representative Forward Curve at Expiry",
                xlabel=r"Tenor $\tau$",
                ylabel=r"Rate $f(t_{exp},\tau)$",
            )
        _show(
            _scatter(
                results["simulated_df"],
                results["simulated_forecast_rates"],
                title="Discount Factor vs Forecast Spot Rate",
                xlabel="Discount Factor",
                ylabel="Forecast Spot Rate",
            )
        )
        _show_line(results["pv_convergence_process"][10:], title="PV Convergence", xlabel="Simulation Path", ylabel="PV")
