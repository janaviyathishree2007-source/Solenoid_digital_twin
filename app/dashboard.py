import streamlit as st, numpy as np, torch, yaml, plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.simulation import ValveParams, simulate_run
from src.faults import FAULT_LABELS, make_params
from src.models import LSTMClassifier, PILSTM
st.set_page_config(page_title="Solenoid Valve Digital Twin", layout="wide")
cfg = yaml.safe_load(open("config.yaml"))

# --- Sidebar controls -------------------------------------------------------
st.sidebar.title("Digital Twin Controls")
fault = st.sidebar.selectbox("Fault condition", FAULT_LABELS, index=0)
switch_freq = st.sidebar.slider("PWM frequency [Hz]", 5, 30, 10, 1)
supply = st.sidebar.slider("Supply pressure [bar]", 3.0, 8.0, 6.0, 0.1) * 1e5
seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
model_choice = st.sidebar.radio("Diagnosis model",
                                ["PI-LSTM", "Baseline LSTM", "Compare both"])
noise_snr = st.sidebar.slider("Sensor SNR [dB] (100 = no noise)",
                              5, 100, 40, 1)

# --- Simulation -------------------------------------------------------------
rng = np.random.default_rng(int(seed))
p = make_params(ValveParams(), fault)
p.P_supply = supply
sim = simulate_run(p, cfg["sim"]["fs"], cfg["sim"]["duration"], switch_freq, rng)

if noise_snr < 100:
    power = (sim["current"] ** 2).mean()
    sigma = np.sqrt(power / (10 ** (noise_snr / 10)))
    i_disp = sim["current"] + rng.normal(0, sigma, sim["current"].shape)
    Pd_disp = sim["pressure_down"] + rng.normal(0, sigma*1e4, sim["pressure_down"].shape)
else:
    i_disp, Pd_disp = sim["current"], sim["pressure_down"]

# --- Valve schematic --------------------------------------------------------
def valve_schematic(x_open_frac, fault_label):
    x_max = p.x_max
    plunger_x = 1.0 + 3.0 * x_open_frac       # schematic coords
    color = {"healthy": "#2ecc71"}.get(fault_label, "#e74c3c")
    fig = go.Figure()
    # Valve body
    fig.add_shape(type="rect", x0=0, y0=0, x1=5, y1=2,
                  line=dict(color="black", width=2), fillcolor="#ecf0f1")
    # Solenoid coil (left)
    fig.add_shape(type="rect", x0=-1.2, y0=0.6, x1=0, y1=1.4,
                  fillcolor="#9b59b6", line=dict(color="black"))
    fig.add_annotation(x=-0.6, y=1.0, text="Coil", showarrow=False, font=dict(color="white"))
    # Plunger (animated position)
    fig.add_shape(type="rect", x0=plunger_x, y0=0.6, x1=plunger_x+1.2, y1=1.4,
                  fillcolor=color, line=dict(color="black", width=2))
    fig.add_annotation(x=plunger_x+0.6, y=1.0, text="Plunger", showarrow=False,
                       font=dict(color="white", size=10))
    # Spring
    sx = np.linspace(plunger_x+1.2, 4.5, 50)
    sy = 1.0 + 0.15 * np.sin(np.linspace(0, 12*np.pi, 50))
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color="gray", width=2),
                             showlegend=False))
    # Ports
    fig.add_shape(type="rect", x0=2.2, y0=-0.3, x1=2.5, y1=0, fillcolor="#3498db")
    fig.add_shape(type="rect", x0=2.6, y0=2.0, x1=2.9, y1=2.3, fillcolor="#e67e22")
    fig.add_shape(type="rect", x0=3.0, y0=-0.3, x1=3.3, y1=0, fillcolor="#95a5a6")
    fig.add_annotation(x=2.35, y=-0.5, text="P (in)", showarrow=False)
    fig.add_annotation(x=2.75, y=2.5, text="A (out)", showarrow=False)
    fig.add_annotation(x=3.15, y=-0.5, text="R (exh)", showarrow=False)
    fig.update_layout(xaxis=dict(range=[-1.5, 5.5], visible=False),
                      yaxis=dict(range=[-1, 3], visible=False, scaleanchor="x"),
                      height=260, margin=dict(l=0, r=0, t=0, b=0),
                      plot_bgcolor="white")
    return fig

# --- Layout -----------------------------------------------------------------
st.title("⚙️ Physics-Informed LSTM Digital Twin — 3/2 Solenoid Valve")
st.caption(f"Fault: **{fault}**  |  Supply: {supply/1e5:.1f} bar  |  PWM: {switch_freq} Hz")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Peak current", f"{i_disp.max():.3f} A")
c2.metric("Mean current", f"{i_disp.mean():.3f} A")
c3.metric("Peak P_down", f"{Pd_disp.max()/1e5:.2f} bar")
c4.metric("Plunger stroke", f"{sim['plunger_pos'].max()*1e3:.2f} mm")

# Valve schematic animated by scrubber
t_idx = st.slider("Time [ms]", 0, len(sim["t"])-1, len(sim["t"])-1, 1)
st.plotly_chart(valve_schematic(float(sim["plunger_pos"][t_idx]) / p.x_max, fault),
                use_container_width=True)

# Live signal traces
fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    subplot_titles=("Coil current [A]", "Downstream pressure [bar]"))
fig.add_trace(go.Scatter(x=sim["t"]*1000, y=i_disp, name="current", line=dict(color="#2980b9")), 1, 1)
fig.add_trace(go.Scatter(x=sim["t"]*1000, y=Pd_disp/1e5, name="P_down", line=dict(color="#27ae60")), 2, 1)
fig.update_xaxes(title_text="time [ms]", row=2, col=1)
fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

# --- AI Diagnosis -----------------------------------------------------------
def build_input():
    w = cfg["train"]["window"]
    x = np.stack([i_disp, Pd_disp], axis=-1)[:w]
    m = x.mean(0, keepdims=True); s = x.std(0, keepdims=True) + 1e-8
    x = ((x - m) / s).T[None]                       # (1, C, T)
    return torch.tensor(x, dtype=torch.float32)

def load(name, pi):
    cls = PILSTM if pi else LSTMClassifier
    m = cls(2, cfg["train"]["hidden"], cfg["train"]["layers"], 10)
    try:
        m.load_state_dict(torch.load(f"models/{name}.pt", map_location="cpu"))
        m.eval(); return m
    except FileNotFoundError:
        return None

st.subheader("🤖 AI Diagnosis")
cols = st.columns(2 if model_choice == "Compare both" else 1)
inp = build_input()
for col, (label, pi, fname) in zip(
    cols,
    [(l, pi, n) for l, pi, n in [
        ("PI-LSTM", True, "pi_full"),
        ("Baseline LSTM", False, "baseline_full")]
     if model_choice in (l, "Compare both")]):
    with col:
        m = load(fname, pi)
        if m is None:
            st.warning(f"{label}: train first via run_all.py")
            continue
        with torch.no_grad():
            probs = torch.softmax(m(inp), 1)[0].numpy()
        pred = FAULT_LABELS[probs.argmax()]
        with st.container(border=True):
            st.markdown(f"### {label}")
            st.markdown(f"**Prediction:** `{pred}`  ({probs.max()*100:.1f}%)")
            st.bar_chart(dict(zip(FAULT_LABELS, probs)), height=220)

st.info(
    "**Digital twin workflow:** Simulate → Inject fault → Record sensor signals → "
    "Diagnose with PI-LSTM. The physics term in training embeds the plunger "
    "force-balance (Eq. 3–5), constraining predictions to physically "
    "plausible regions when training data is scarce."
)