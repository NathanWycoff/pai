"""Chat UI. Run with:  streamlit run app.py"""
import streamlit as st

import tutor

st.set_page_config(page_title="Quiz tutor")

with st.sidebar:
    student = st.text_input("Student ID", "test-student")
    week = st.selectbox("Week", tutor.list_weeks())
    every = st.number_input("Remind every N student messages (0 = never)", 0, 50, 1)
    debug = st.checkbox("Show what the model was sent", True)

quiz = tutor.load_quiz(week)
st.title(f"Quiz prep: {quiz['topic']}")


def show(turn):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if debug and turn["role"] == "assistant":
            st.caption("reminder sent" if turn.get("reminder") else "no reminder")


for t in tutor.history(student, week):
    show(t)

if msg := st.chat_input("Ask about this week's quiz"):
    show({"role": "user", "content": msg})
    try:
        with st.spinner("Thinking..."):
            out = tutor.tutor_turn(student, week, msg, every)
    except Exception as e:  # model server down, bad placeholder, ...
        st.error(f"{type(e).__name__}: {e}")
        st.stop()
    show({"role": "assistant", **out})
    st.session_state["last_messages"] = out["messages"]

if debug and "last_messages" in st.session_state:
    with st.sidebar.expander("Last request, exactly as sent"):
        if tutor.backend() == "hf":  # the one string the model read, special tokens included
            st.text(tutor.hf_prompt(st.session_state["last_messages"]))
        else:
            for m in st.session_state["last_messages"]:
                st.markdown(f"**{m['role']}**")
                st.text(m["content"])
