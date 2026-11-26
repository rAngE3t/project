import streamlit as st

from agent.orchestrator import run_agent


st.set_page_config(
    page_title="AI Visa Assistant",
    page_icon="✈️"
)

st.title("✈️ AI Visa & Travel Assistant")

st.write(
    "Ask about visa requirements, flights, hotels, "
    "weather and travel planning."
)

question = st.text_area(
    "Ask your question"
)

if st.button("Ask AI"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Thinking..."):

            result = run_agent(question)

        st.subheader("Answer")

        st.write(result)