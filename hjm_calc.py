import numpy as np
import pandas as pd


FACTORS = 3
FIT_DEGREES = (0, 3, 3)
MC_TENOR_MAX = 25.0
MC_TENOR_STEPS = 51
PROJECTION_HORIZON_YEARS = 5.0
CAPLET_EXPIRY = 1.0
CAPLET_MATURITY = 2.0
CAPLET_STRIKE = 0.03
NOTIONAL = 1e6


def parse_tenor(column):
    text = str(column).strip()
    if "/" not in text:
        return float(text)
    num, den, *_ = text.split("/")
    return float(num) / float(den)


def load_data():
    dataframe = pd.read_csv("hjm_data.csv").set_index("time") / 100
    tenors = np.array([parse_tenor(column) for column in dataframe.columns], dtype=float)
    return dataframe, tenors, dataframe.to_numpy(dtype=float)


def integrate_samples(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.size < 2:
        return 0.0
    return float(np.trapezoid(ys, xs))


def simulation(f, tenors, drift, vols, timeline, rng):
    f = np.asarray(f, dtype=float)
    tenors = np.asarray(tenors, dtype=float)
    drift = np.asarray(drift, dtype=float)
    timeline = np.asarray(timeline, dtype=float)
    vols = np.asarray(vols, dtype=float).T  # factors x tenors

    yield timeline[0], f.copy()
    for t_prev, t in zip(timeline[:-1], timeline[1:]):
        dt = t - t_prev
        sqrt_dt = np.sqrt(dt)
        fprev = f
        f = f.copy()
        shocks = (vols.T @ rng.normal(size=vols.shape[0])) * sqrt_dt

        for i in range(tenors.size):
            j = i + 1 if i < tenors.size - 1 else i - 1
            dfd_t = (fprev[j] - fprev[i]) / (tenors[j] - tenors[i])
            f[i] = fprev[i] + drift[i] * dt + shocks[i] + dfd_t * dt
        yield t, f


def integration_all(tau, fitted_coeffs):
    if tau <= 0.0:
        return 0.0
    xs = np.linspace(0.0, tau, int(np.ceil(tau / 0.01)) + 1)
    return sum(np.trapezoid(np.polyval(coeffs, xs), xs) * np.polyval(coeffs, tau) for coeffs in fitted_coeffs)


def run_model(seed, n_simulations, n_timesteps, projection_steps):
    dataframe, tenors, hist_rates = load_data()
    rng = np.random.default_rng(seed)

    diff_rates = np.diff(hist_rates, axis=0)
    sigma = np.cov(diff_rates.T) * 252
    eigval, eigvec = np.linalg.eigh(sigma)
    idx = eigval.argsort()[::-1][:FACTORS]
    princ_comp = eigvec[:, idx]
    vols = princ_comp * np.sqrt(eigval[idx])

    fitted_vols = [np.polyfit(tenors, vols[:, i], FIT_DEGREES[i]) for i in range(FACTORS)]

    mc_tenors = np.linspace(0.0, MC_TENOR_MAX, MC_TENOR_STEPS)
    mc_vols = np.array([np.polyval(coeffs, mc_tenors) for coeffs in fitted_vols], dtype=float).T
    mc_drift = np.array([integration_all(tau, fitted_vols) for tau in mc_tenors], dtype=float)

    curve_spot = hist_rates[-1]
    proj_timeline = np.linspace(0.0, PROJECTION_HORIZON_YEARS, projection_steps)
    proj_rates = np.array(
        [curve for _, curve in simulation(curve_spot, mc_tenors, mc_drift, mc_vols, proj_timeline, rng)],
        dtype=float,
    )

    forecast_tenors = np.linspace(0.0, CAPLET_MATURITY - CAPLET_EXPIRY, 15)
    caplet_timeline = np.linspace(0.0, CAPLET_MATURITY, n_timesteps)
    simulated_forecast_rates, simulated_df, pv_convergence_process = [], [], []
    representative_curve_fwd = None
    pv_sum = 0.0

    for i in range(1, n_simulations + 1):
        rate_forecast = None
        discount_times, discount_rates = [], []

        for t, curve_fwd in simulation(curve_spot, mc_tenors, mc_drift, mc_vols, caplet_timeline, rng):
            if t <= CAPLET_EXPIRY:
                discount_times.append(t)
                discount_rates.append(np.interp(0.0, mc_tenors, curve_fwd))
            if t >= CAPLET_EXPIRY and rate_forecast is None:
                rate_forecast = integrate_samples(forecast_tenors, np.interp(forecast_tenors, mc_tenors, curve_fwd))
                if representative_curve_fwd is None:
                    representative_curve_fwd = curve_fwd

        df = np.exp(-integrate_samples(discount_times, discount_rates))
        pv = max(0.0, rate_forecast - CAPLET_STRIKE) * (CAPLET_MATURITY - CAPLET_EXPIRY) * NOTIONAL * df
        pv_sum += pv

        simulated_forecast_rates.append(rate_forecast)
        simulated_df.append(df)
        pv_convergence_process.append(pv_sum / i)

    return {
        "dataframe": dataframe,
        "tenors": tenors,
        "hist_rates": hist_rates,
        "diff_rates": diff_rates,
        "sigma": sigma,
        "eigval": eigval,
        "princ_comp": princ_comp,
        "vols": vols,
        "fitted_vols": fitted_vols,
        "mc_tenors": mc_tenors,
        "mc_vols": mc_vols,
        "mc_drift": mc_drift,
        "curve_spot": curve_spot,
        "proj_timeline": proj_timeline,
        "proj_rates": proj_rates,
        "simulated_df": simulated_df,
        "simulated_forecast_rates": simulated_forecast_rates,
        "pv_convergence_process": pv_convergence_process,
        "representative_curve_fwd": representative_curve_fwd,
        "final_value": float(pv_convergence_process[-1]),
    }
