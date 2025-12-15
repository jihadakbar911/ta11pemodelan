"""
Streamlit app untuk demo Stiff ODE (Van der Pol mu besar) dan perbandingan solver.

"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp


# ---------- Model Van der Pol ----------
def vdp_stiff(t, y, mu):
    y1, y2 = y
    dy1 = y2
    dy2 = mu * (1 - y1**2) * y2 - y1
    return np.array([dy1, dy2])


def vdp_jac(t, y, mu):
    y1, y2 = y
    return np.array(
        [
            [0.0, 1.0],
            [(-2 * mu * y1 * y2) - 1.0, mu * (1 - y1**2)],
        ]
    )


# ---------- Euler eksplisit fixed-step ----------
def euler_forward(mu, y0, t_span, h, explode_norm=1e6):
    t0, tf = t_span
    t_values = [t0]
    y_values = [np.array(y0, dtype=float)]
    explode_reason = None
    t = t0
    y = np.array(y0, dtype=float)

    while t < tf:
        dydt = vdp_stiff(t, y, mu)
        y = y + h * dydt
        t += h
        t_values.append(t)
        y_values.append(y.copy())

        if not np.all(np.isfinite(y)):
            explode_reason = "NaN/Inf terdeteksi"
            break
        if np.linalg.norm(y, ord=2) > explode_norm:
            explode_reason = f"> {explode_norm:g} (meledak)"
            break

    return np.array(t_values), np.array(y_values).T, explode_reason


# ---------- SciPy solve_ivp runner ----------
def run_solve_ivp(mu, y0, t_span, method, use_jac=True, rtol=1e-6, atol=1e-9, n_eval=800):
    kwargs = {"method": method, "rtol": rtol, "atol": atol}
    if use_jac and method.lower() in {"radau", "bdf"}:
        kwargs["jac"] = lambda t, y: vdp_jac(t, y, mu)

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    start = time.perf_counter()
    sol = solve_ivp(lambda t, y: vdp_stiff(t, y, mu), t_span, y0, t_eval=t_eval, **kwargs)
    elapsed = time.perf_counter() - start
    return sol, elapsed


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Stiff ODE Demo (Van der Pol)", layout="wide")
st.title("Simulasi Sistem Kaku (Van der Pol, mu besar)")
st.write(
    "Demo ketidakstabilan metode eksplisit pada sistem kaku dan perbandingan solver "
    "SciPy (RK45 vs Radau/BDF)."
)

with st.sidebar:
    st.header("Pengaturan")
    mu = st.number_input("mu (tingkat kekakuan)", min_value=1.0, max_value=5000.0, value=1000.0, step=100.0)
    y1_0 = st.number_input("y1(0)", value=2.0)
    y2_0 = st.number_input("y2(0)", value=0.0)
    t_end = st.number_input("t akhir", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    h_euler = st.number_input("h Euler (fixed step)", min_value=1e-5, max_value=1e-1, value=1e-3, step=1e-4, format="%.5f")
    n_eval = st.slider("Jumlah titik t_eval (solve_ivp)", min_value=200, max_value=2000, value=800, step=100)
    rtol = st.number_input("rtol (solve_ivp)", min_value=1e-12, max_value=1e-2, value=1e-6, step=1e-6, format="%.1e")
    atol = st.number_input("atol (solve_ivp)", min_value=1e-12, max_value=1e-6, value=1e-9, step=1e-9, format="%.1e")
    show_phase = st.checkbox("Tampilkan plot fase (y1 vs y2)", value=True)

y0 = [y1_0, y2_0]
t_span = (0.0, t_end)

col1, col2 = st.columns(2)

# ---------- Euler eksplisit ----------
with col1:
    st.subheader("Euler Eksplisit (fixed step)")
    t_euler, y_euler, reason = euler_forward(mu, y0, t_span, h_euler)
    fig_euler, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t_euler, y_euler[0], label="y1 (Euler)")
    ax.plot(t_euler, y_euler[1], linestyle="--", label="y2 (Euler)")
    ax.set_xlabel("t")
    ax.set_ylabel("state")
    ax.set_title("Trajektori Euler")
    ax.legend()
    st.pyplot(fig_euler, clear_figure=True)
    status_text = reason or "Selesai tanpa meledak"
    st.info(f"Status: {status_text}. Langkah diambil: {len(t_euler)}")

# ---------- Solver SciPy ----------
with col2:
    st.subheader("Solver SciPy (adaptif / stiff)")
    methods = ["RK45", "Radau", "BDF"]
    perf_rows = []
    for m in methods:
        sol, elapsed = run_solve_ivp(mu, y0, t_span, m, use_jac=True, rtol=rtol, atol=atol, n_eval=n_eval)
        perf_rows.append(
            {
                "Metode": m,
                "Status": "Berhasil" if sol.success else "Gagal",
                "nfev": sol.nfev,
                "Waktu (detik)": elapsed,
            }
        )
        if sol.success:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(sol.t, sol.y[0], label=f"y1-{m}")
            ax.plot(sol.t, sol.y[1], linestyle="--", label=f"y2-{m}")
            ax.set_xlabel("t")
            ax.set_ylabel("state")
            ax.set_title(f"Trajektori {m}")
            ax.legend()
            st.pyplot(fig, clear_figure=True)
    perf_df = pd.DataFrame(perf_rows)
    st.dataframe(perf_df, use_container_width=True)

# ---------- Plot fase ----------
if show_phase:
    st.subheader("Plot fase (y1 vs y2)")
    fig, ax = plt.subplots(figsize=(5, 5))
    # Euler phase
    ax.plot(y_euler[0], y_euler[1], label="Euler", color="gray", alpha=0.7)
    # Solver success phases
    for row in perf_rows:
        method = row["Metode"]
        # Retrieve corresponding solution by rerunning to avoid storing all figs
        sol, _ = run_solve_ivp(mu, y0, t_span, method, use_jac=True, rtol=rtol, atol=atol, n_eval=n_eval)
        if sol.success:
            ax.plot(sol.y[0], sol.y[1], label=method)
    ax.set_xlabel("y1")
    ax.set_ylabel("y2")
    ax.legend()
    st.pyplot(fig, clear_figure=True)

st.caption("Catatan: Sistem kaku (mu besar) membuat metode eksplisit butuh h sangat kecil untuk stabil; solver stiff (Radau/BDF) biasanya lebih efisien.")
