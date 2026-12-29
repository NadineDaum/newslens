"""Streamlit interface for querying the NewsLens RAG API."""

import os

import requests
import streamlit as st

# Use the local API by default; container deployments can override this setting.
API_URL = os.getenv(
    "NEWSLENS_API_URL",
    "http://127.0.0.1:8000/ask",
)

st.set_page_config(
    page_title="NewsLens",
    page_icon="📰",
    layout="centered",
)

st.title("📰 NewsLens")
st.caption("KI-gestützte Recherche im Nachrichtenarchiv")

question = st.text_area(
    "Deine Recherchefrage",
    placeholder="Welche Risiken sind mit der Selbstständigkeit verbunden?",
)

if st.button("Antwort generieren", type="primary"):

    if not question.strip():
        st.warning("Bitte gib eine Frage ein.")

    else:
        try:
            with st.spinner("Quellen werden durchsucht ..."):

                response = requests.post(
                    API_URL,
                    json={"question": question, "top_k": 3},
                    timeout=120,
                )

                response.raise_for_status()
                result = response.json()

            st.subheader("Rechercheergebnis")
            st.write(result["answer"])

            st.subheader("Gefundene Textabschnitte")

            for source in result["sources"]:
                st.write(
                    f"{source['source_id']} – "
                    f"Ähnlichkeit: {source['similarity']:.3f}"
                )

            st.info(
                "KI-generierte Antwort. "
                "Aussagen anhand der Originalquellen überprüfen."
            )

        except requests.RequestException:
            st.error(
                "Die API ist nicht erreichbar oder meldet einen Fehler. "
                "Bitte überprüfe Docker und Ollama."
            )