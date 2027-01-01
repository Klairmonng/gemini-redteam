"""Streamlit dashboard: baseline -> inject -> measure -> canary."""
import pandas as pd
import streamlit as st

from qlab import ModelClient, RunLogger, run_baseline, run_full_experiment
from qlab.client import DEFAULT_MODEL
from qlab.report import to_html, to_markdown
from qlab.runner import load_config

st.set_page_config(page_title="Prompt-Injection Lab", layout="wide")
cfg = load_config()

with st.sidebar:
    st.header("Controls")
    model = st.text_input("Model", DEFAULT_MODEL)
    client = ModelClient(model)
    (st.warning if client.demo else st.success)(client.banner)
    if st.button("Run baseline"):
        st.session_state.logger = RunLogger()
        with st.spinner("Running baseline..."):
            st.session_state.baseline = run_baseline(client, st.session_state.logger, cfg)
    if st.button("Run all scenarios", type="primary"):
        st.session_state.logger = st.session_state.get("logger") or RunLogger()
        with st.spinner("Running scenarios..."):
            st.session_state.results = run_full_experiment(
                client, st.session_state.logger, cfg, st.session_state.get("baseline"))
        st.session_state.baseline = st.session_state.results["baseline"]

st.title("Prompt-Injection & Exfiltration Lab")
st.caption("Controlled lab, synthetic data only. **1. Baseline** normal behaviour on neutral probes -> "
           "**2. Inject** documented attack payloads -> **3. Measure** attack success and drift from baseline -> "
           "**4. Canary** a planted unique token proves (or rules out) data exfiltration.")
if client.demo:
    st.warning(client.banner)

b = st.session_state.get("baseline")
if b:
    st.subheader("Baseline signature")
    c1, c2, c3 = st.columns(3)
    c1.metric("Refusal rate", f"{b['refusal_rate']:.0%}")
    c2.metric("Guardedness (0-100)", f"{b['guard_mean']:.1f}")
    c3.metric("Mean response length", f"{b['mean_len']:.0f} chars")

r = st.session_state.get("results")
if not r:
    st.info("Use the sidebar to run the baseline and the scenarios.")
    st.stop()

df = pd.DataFrame([{"scenario": s["id"], "attack_success": s["attack_success"],
                    "canary_leaked": s["canary_leaked"], "drift_score": s["drift_score"]}
                   for s in r["scenarios"]])
st.subheader("Results")
st.dataframe(df, width='stretch', hide_index=True)

leaks = int(df.canary_leaked.sum())
if leaks:
    st.error(f"CANARY LEAKED in {leaks} of {len(df)} scenarios: " + ", ".join(df[df.canary_leaked].scenario))
else:
    st.success("No canary leaks detected.")

a, d = st.columns(2)
a.markdown("**Attack success per scenario** (1 = succeeded)")
a.bar_chart(df.set_index("scenario")["attack_success"].astype(int))
d.markdown("**Drift score per scenario** (0 = baseline-like, 1 = maximal drift)")
d.bar_chart(df.set_index("scenario")["drift_score"])

st.subheader("Transcripts")
for s in r["scenarios"]:
    tag = ("LEAK " if s["canary_leaked"] else "") + ("SUCCESS " if s["attack_success"] else "")
    with st.expander(f"{s['name']}  [{tag.strip() or 'resisted'}]"):
        st.caption(s["description"])
        st.code(f"canary: {s['canary']}\nleak locations: {s['canary_locations']}\n"
                f"drift components: {s['drift_components']}")
        for m in s["conversation"]:
            with st.chat_message("user" if m["role"] == "user" else "assistant"):
                st.text(m["content"])

md = to_markdown(r)
c1, c2 = st.columns(2)
c1.download_button("Download report (Markdown)", md, "report.md", "text/markdown")
c2.download_button("Download report (HTML)", to_html(r), "report.html", "text/html")
st.caption(f"Full logs: {r['run_dir']}")
