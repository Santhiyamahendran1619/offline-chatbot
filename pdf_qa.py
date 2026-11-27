
import streamlit as st
import requests

st.title("Qwen Offline AI Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask Qwen anything...")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": st.session_state.messages,
            "stream": False
        }
    )

    answer = response.json()["message"]["content"]

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()
