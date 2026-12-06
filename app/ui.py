import os
import uuid
import requests
import streamlit as st
 
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
 
st.set_page_config(
    page_title="Flight Rebooking Assistant (Group 174)",
    page_icon="✈️",
    layout="wide",
)
 
if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_scratchpad" not in st.session_state:
    st.session_state.latest_scratchpad = {}
if "latest_trace" not in st.session_state:
    st.session_state.latest_trace = []
if "latest_citations" not in st.session_state:
    st.session_state.latest_citations = []
 
st.title("✈️ Airline Disruption & Flight Rebooking Assistant")
st.caption("BITS Pilani WILP — Conversational AI Assignment (Group 174) | Session 4 ReAct + Session 5 Scratchpad + Session 6 Hybrid RAG")
 
with st.sidebar:
    st.header("Session Controls")
    st.code(f"Session ID: {st.session_state.session_id}")
    if st.button("🔄 Reset Conversation", use_container_width=True):
        try:
            requests.post(f"{API_BASE_URL}/reset/{st.session_state.session_id}", timeout=5)
        except requests.RequestException:
            pass
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.latest_scratchpad = {}
        st.session_state.latest_trace = []
        st.session_state.latest_citations = []
        st.rerun()
 
    st.divider()
    st.subheader("Demo Prompts")
    st.markdown(
        "- `My flight was cancelled, PNR is AI901X, need evening Economy Flex`\n"
        "- `Actually make it tomorrow morning in Business instead`\n"
        "- `Is there a fee if I switch to Business class?`\n"
        "- `Book option 1` → `Yes, confirm`\n"
        "- `My last name is Verma, flying from Delhi`"
    )
 
    st.divider()
    st.subheader("RAISE Scratchpad State")
    if st.session_state.latest_scratchpad:
        sp = st.session_state.latest_scratchpad
        st.metric("Dialogue Stage", sp.get("stage", "LOOKUP"))
        st.json({
            "pnr": sp.get("pnr"),
            "route": f"{sp.get('origin')} -> {sp.get('destination')}" if sp.get("origin") else None,
            "target_date": sp.get("target_date"),
            "time_window": sp.get("time_window"),
            "fare_class": sp.get("fare_class"),
            "selected_flight_id": sp.get("selected_flight_id"),
            "awaiting_confirmation": sp.get("awaiting_confirmation"),
            "confirmation_id": sp.get("confirmation_id"),
        })
    else:
        st.info("Send a message to inspect live working memory.")
 
    if st.session_state.latest_citations:
        st.subheader("Policy Citations (RAG)")
        for cite in st.session_state.latest_citations:
            st.success(cite)
 
    st.subheader("ReAct Tool Trace")
    if st.session_state.latest_trace:
        for step in st.session_state.latest_trace:
            with st.expander(f"Step {step.get('step')}: {step.get('action') or 'Reasoning'}"):
                st.write("**Thought:**", step.get("thought"))
                if step.get("arguments"):
                    st.write("**Arguments:**", step.get("arguments"))
                if step.get("observation"):
                    st.write("**Observation:**", step.get("observation"))
    else:
        st.caption("No tool calls recorded yet.")
 
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
 
if prompt := st.chat_input("Enter your PNR, flight preference, or policy question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
 
    with st.chat_message("assistant"):
        try:
            resp = requests.post(
                f"{API_BASE_URL}/chat",
                json={"session_id": st.session_state.session_id, "message": prompt},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            reply = data["reply"]
            st.markdown(reply)
 
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state.latest_scratchpad = data.get("scratchpad", {})
            st.session_state.latest_trace = data.get("react_trace", [])
            st.session_state.latest_citations = data.get("policy_citations", [])
            st.rerun()
        except requests.RequestException as exc:
            err_msg = f"Cannot reach FastAPI backend at `{API_BASE_URL}`. Start the API server first. ({exc})"
            st.error(err_msg)