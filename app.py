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


def show(turn, opening=False):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if debug and turn["role"] == "assistant":
            st.caption("opening message" if opening
                       else "reminder sent" if turn.get("reminder") else "no reminder")


turns = tutor.history(student, week)
if not turns:  # new chat for this student and week: the tutor speaks first
    try:
        with st.spinner("Getting this week's session ready..."):
            out = tutor.opening_turn(student, week)
    except Exception as e:  # model server down, bad placeholder, ...
        st.error(f"{type(e).__name__}: {e}")
        st.stop()
    st.session_state["last_messages"] = out["messages"]
    turns = [{"role": "assistant", **out}]

for i, t in enumerate(turns):
    show(t, opening=(i == 0 and t["role"] == "assistant"))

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
