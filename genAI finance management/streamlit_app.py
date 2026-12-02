import streamlit as st
import requests


st.set_page_config(
    page_title="AI Financial Analyst",
    page_icon="📈",
    layout="wide"
)


st.title("📈 Multi-Agent Financial Analyst")

st.write(
    "Analyze a publicly traded company using multiple AI agents."
)


ticker = st.text_input(
    "Enter stock ticker",
    placeholder="Example: NVDA"
)


if st.button("Analyze"):

    if not ticker:
        st.warning("Please enter a ticker.")
    else:

        with st.spinner(
            "Running financial, technical, sentiment and risk agents..."
        ):

            response = requests.post(
                "http://127.0.0.1:8000/analyze",
                json={
                    "ticker": ticker
                }
            )

        if response.status_code != 200:

            st.error(response.text)

        else:

            result = response.json()

            st.success("Analysis completed.")

            st.markdown("## Financial Analysis")
            st.write(
                result["financial"]["analysis"]
            )

            st.markdown("## Technical Analysis")
            st.write(
                result["technical"]["analysis"]
            )

            st.markdown("## News & Sentiment")
            st.write(
                result["sentiment"]["analysis"]
            )

            st.markdown("## Risk Analysis")
            st.write(
                result["risk"]
            )

            st.markdown("---")

            st.markdown("# Final Research Report")

            st.write(
                result["report"]
            )