"""Live demo.  streamlit run app.py"""
import numpy as np, streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
import demo_core as D

st.set_page_config(page_title="When should we trust the AI?", layout="wide")
st.title("When should a fast AI hand over to a careful calculator?")
st.caption("A neural network predicts how a wave moves. At each step a reliability signal decides whether to trust it "
           "or call the exact numerical solver. Reliability-Aware Adaptive Correction of Neural Operators, 1D Burgers equation.")

PRESETS = {"Familiar physics (viscosity 0.02)": 0.02, "Unfamiliar (0.008)": 0.008, "Very unfamiliar (0.005)": 0.005}
with st.sidebar:
    st.header("Inputs")
    pre = st.radio("Preset", list(PRESETS) + ["Custom"], index=2)
    nu = st.slider("Viscosity (how 'thick' the fluid is)", 0.004, 0.03, PRESETS.get(pre, 0.01), 0.001, format="%.3f")
    if D.TRAIN_NU[0] <= nu <= D.TRAIN_NU[1]: st.success("Inside the range the AI was trained on (0.01 to 0.03)")
    elif nu >= 0.007: st.warning("Outside the training range: mild shift")
    else: st.error("Far outside the training range: strong shift")
    ic = st.selectbox("Starting wave", ["Random smooth wave (like training)", "Single sine", "Two bumps", "Build your own"])
    kw = {}
    if ic.startswith("Random"): kw["seed"] = st.number_input("Random seed", 0, 9999, 3)
    elif ic != "Build your own": kw["amp"] = st.slider("Height", 0.3, 1.5, 1.0, 0.1)
    else:
        kw.update(a1=st.slider("Wave 1", -1.0, 1.0, 1.0, 0.05), a2=st.slider("Wave 2", -1.0, 1.0, 0.5, 0.05),
                  a3=st.slider("Wave 3", -1.0, 1.0, 0.25, 0.05), p2=st.slider("Shift of wave 2", 0.0, 6.28, 0.0, 0.1),
                  p3=st.slider("Shift of wave 3", 0.0, 6.28, 0.0, 0.1))
    if not ic.startswith("Random"): st.caption("Hand-made waves differ from the training waves, so the AI may struggle even at normal viscosity.")
    st.header("Controller")
    mode = st.radio("Rule for calling the solver", ["Reliability signal", "Solver every N steps (simple baseline)"])
    if mode.startswith("Reliability"):
        trig = D.KINDS[st.selectbox("Signal", list(D.KINDS))]
        how = st.radio("How to set the threshold", ["Solver budget (you choose)", "Calibrated threshold (frozen on training-range data)"])
        budget = st.slider("Allowed solver use (share of steps)", 0.0, 1.0, 0.3, 0.05) if how.startswith("Solver") else None
        caution = 1.0; fixed_k = None
    else:
        trig, caution, budget = "disagreement", 1.0, None; fixed_k = st.slider("N", 1, 20, 4)

u0 = D.make_ic(ic, **kw)
R = D.run_demo(u0, nu, trig, caution, fixed_k, budget)
x = R["x"]; fired = R["fired"]

c = st.columns(4)
c[0].metric("Solver used", f"{100*R['frac']:.0f}% of steps")
c[1].metric("Error, AI alone", f"{100*R['err_ai'][-1]:.2f}%")
c[2].metric("Error, hybrid", f"{100*R['err_hy'][-1]:.2f}%", delta=f"{(R['err_hy'][-1]/max(R['err_ai'][-1],1e-12)-1)*100:+.0f}% vs AI alone", delta_color="inverse")
c[3].metric("Time simulated", "1.0 (20 steps)")

lo, hi = float(min(R["exact"].min(), R["ai"].min(), R["hybrid"].min())), float(max(R["exact"].max(), R["ai"].max(), R["hybrid"].max()))
pad = 0.1 * (hi - lo + 1e-9)
def traces(n):
    called = n > 0 and fired[n - 1]
    return [go.Scatter(x=x, y=R["exact"][n], name="Exact answer", line=dict(color="black", width=3)),
            go.Scatter(x=x, y=R["ai"][n], name="AI alone", line=dict(color="#1f77b4", dash="dash", width=2.5)),
            go.Scatter(x=x, y=R["hybrid"][n], name="Hybrid (AI + solver)", line=dict(color="#d62728" if called else "#2ca02c", width=3))]
frames = [go.Frame(data=traces(n), name=str(n), layout=go.Layout(title=dict(text=(
    f"Step {n} of 20" + ("" if n == 0 else ("  |  SOLVER CALLED" if fired[n-1] else "  |  AI trusted"))))) ) for n in range(21)]
fig = go.Figure(data=traces(0), frames=frames)
fig.update_layout(height=520, yaxis=dict(range=[lo - pad, hi + pad], title="wave height"), xaxis_title="position",
    title=dict(text="Step 0 of 20"), legend=dict(orientation="h", x=1, xanchor="right", y=1.12),
    updatemenus=[dict(type="buttons", x=0.0, y=1.18, buttons=[
        dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True)]),
        dict(label="Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
    sliders=[dict(steps=[dict(method="animate", label=str(n), args=[[str(n)], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for n in range(21)],
                  currentvalue=dict(prefix="Step: "), pad=dict(t=50))])
st.plotly_chart(fig, width="stretch")
st.caption("Green line: the hybrid is using the AI's step. Red line: the solver was called for that step.")

steps = np.arange(1, 21)
sub = make_subplots(rows=1, cols=2, subplot_titles=("Reliability signal at each step", "Error against the exact answer"))
if R["signal"] is not None:
    sub.add_bar(x=steps, y=R["signal"], marker_color=["#d62728" if f else "#2ca02c" for f in fired], name="signal", row=1, col=1)
    if R["threshold"] is not None: sub.add_hline(y=R["threshold"], line_dash="dash", annotation_text="threshold", row=1, col=1)
else:
    sub.add_bar(x=steps, y=fired.astype(float), marker_color=["#d62728" if f else "#2ca02c" for f in fired], name="solver", row=1, col=1)
sub.add_scatter(x=steps, y=np.maximum(R["err_ai"], 1e-9), name="AI alone", line=dict(color="#1f77b4", dash="dash"), row=1, col=2)
sub.add_scatter(x=steps, y=np.maximum(R["err_hy"], 1e-9), name="Hybrid", line=dict(color="#2ca02c"), row=1, col=2)
sub.update_yaxes(type="log", row=1, col=2); sub.update_xaxes(title_text="step")
sub.update_layout(height=330, showlegend=True, legend=dict(orientation="h", y=-0.3))
st.plotly_chart(sub, width="stretch")
st.info("How to read it: the signal bars turn red when they cross the threshold, and that is when the solver steps in. "
        "Try viscosity 0.005: the AI alone drifts badly, the signal is high on every step, and the system hands over to the solver. "
        "Then move the solver budget: the system spends its limited solver calls on the riskiest steps.")
