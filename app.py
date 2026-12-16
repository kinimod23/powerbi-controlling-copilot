import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Controlling AI Copilot", layout="wide")
st.markdown("""
    <style>
    .block-container { padding-top: 1rem; padding-bottom: 1rem; padding-left: 1rem; padding-right: 1rem; }
    </style>
""", unsafe_allow_html=True)

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
client = genai.Client(api_key=api_key, http_options={"timeout": 15000})

@st.cache_data
def load_data():
    df = pd.read_csv("controlling_data.csv")
    df["Varianz_CHF"] = df["Actual_CHF"] - df["Budget_CHF"]
    df["Varianz_Pct"] = ((df["Varianz_CHF"] / df["Budget_CHF"]) * 100).round(1)
    return df

@st.cache_data(ttl=3600, show_spinner=False)
def get_auto_commentary(standort: str, kst: str, data_md: str) -> str:
    system_prompt = (
        "Du bist ein präziser Corporate Controlling Assistent für ein Schweizer Asset Management Unternehmen. "
        "Analysiere die folgenden geprüften Ist/Budget-Daten inklusive Buchungstexten. "
        "Nenne in 3 kurzen, prägnanten Bulletpoints die Haupttreiber der Abweichung. "
        "Nutze ausschließlich die gelieferten Zahlen, erfinde nichts."
    )
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"Daten für die aktuelle Auswahl:\n{data_md}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        return response.text
    except Exception:
        return "⚠️ *Hinweis: Die KI-Analyse ist aufgrund hoher Auslastung kurzzeitig nicht erreichbar. Bitte Filter erneut wählen oder eine Rückfrage stellen.*"

df = load_data()

query_params = st.query_params
selected_standort = query_params.get("standort", "Alle")
selected_kst = query_params.get("kst", "Alle")

filtered_df = df.copy()
if selected_standort != "Alle":
    filtered_df = filtered_df[filtered_df["Standort"] == selected_standort]
if selected_kst != "Alle":
    filtered_df = filtered_df[filtered_df["Kostenstelle"] == selected_kst]

st.subheader("🤖 Corporate Controlling Copilot")
st.caption(f"**Aktiver Power BI Kontext:** Standort = `{selected_standort}` | Kostenstelle = `{selected_kst}`")

tot_budget = filtered_df["Budget_CHF"].sum()
tot_actual = filtered_df["Actual_CHF"].sum()
tot_var = tot_actual - tot_budget
tot_var_pct = (tot_var / tot_budget * 100) if tot_budget != 0 else 0

col1, col2, col3 = st.columns(3)
col1.metric("Budget", f"{tot_budget:,.0f} CHF")
col2.metric("Actual", f"{tot_actual:,.0f} CHF")
col3.metric("Varianz", f"{tot_var:+,.0f} CHF", f"{tot_var_pct:+.1f}%", delta_color="inverse")

st.divider()

context_key = f"{selected_standort}_{selected_kst}"
data_markdown = filtered_df.to_markdown(index=False)

if "last_context" not in st.session_state or st.session_state.last_context != context_key:
    st.session_state.last_context = context_key
    st.session_state.messages = []
    with st.spinner("Analysiere Varianzen & Buchungstexte..."):
        auto_commentary = get_auto_commentary(selected_standort, selected_kst, data_markdown)
        st.session_state.messages.append({"role": "assistant", "content": auto_commentary})

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_prompt := st.chat_input("Rückfrage zu diesen Zahlen stellen..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Prüfe Belege..."):
            try:
                history_text = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages])
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"Daten:\n{data_markdown}\n\nBisheriger Verlauf:\n{history_text}",
                    config=types.GenerateContentConfig(
                        system_instruction="Du bist ein Corporate Controlling Experte. Beantworte die letzte Frage des Users ausschließlich auf Basis der gelieferten Daten.",
                        temperature=0.1,
                    ),
                )
                reply = response.text
            except Exception:
                reply = "⚠️ *Die KI ist gerade ausgelastet. Bitte sende deine Frage in ein paar Sekunden noch einmal.*"
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
