import streamlit as st
import requests
import json
from base64 import b64encode

st.set_page_config(page_title="RAG Agent Frontend", layout="wide")

import os
API_URL = os.getenv("API_URL", "http://api:8000/api")

import uuid

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

st.title("LangGraph RAG Orchestration")

# Config Sidebar
with st.sidebar:
    st.header("Session Configuration")
    
    # Try fetching existing config
    try:
        config_resp = requests.get(f"{API_URL}/config/{st.session_state.session_id}")
        config_data = config_resp.json()
    except Exception as e:
        print(f"Error fetching config: {e}")
        config_data = {
            "llm": "gpt-4o",
            "embedding_model": "text-embedding-3-small",
            "chunk_size": 500,
            "chunk_overlap": 50,
            "retrieval_k": 5,
            "temperature": 0.1
        }

    llm = st.selectbox("LLM Provider", ["gpt-4o", "gpt-3.5-turbo", "claude", "gpt-4o-mini", "gpt-4.1-mini"], index=["gpt-4o", "gpt-3.5-turbo", "claude", "gpt-4o-mini", "gpt-4.1-mini"].index(config_data.get("llm", "gpt-4o-mini")))
    embed_model_options = ["text-embedding-3-small", "all-MiniLM-L6-v2", "openai-fallback"]
    current_embed = config_data.get("embedding_model", "text-embedding-3-small")
    embed_index = embed_model_options.index(current_embed) if current_embed in embed_model_options else 0
    embed_model = st.selectbox("Embedding", embed_model_options, index=embed_index)
    
    chunk_size = st.slider("Chunk Size", 100, 2000, config_data.get("chunk_size", 500))
    retrieval_k = st.slider("Retrieval K", 1, 20, config_data.get("retrieval_k", 5))
    temperature = st.slider("Temperature", 0.0, 1.0, config_data.get("temperature", 0.1))
    
    if st.button("Save Config"):
        new_config = {
            "session_id": st.session_state.session_id,
            "config": {
                "llm": llm,
                "embedding_model": embed_model,
                "chunk_size": chunk_size,
                "retrieval_k": retrieval_k,
                "temperature": temperature
            }
        }
        resp = requests.post(f"{API_URL}/config", json=new_config)
        if resp.status_code == 200:
            st.success("Config saved globally via API.")
            
    st.divider()
    st.header("Document Upload")
    uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf"])
    if uploaded_file and st.button("Index Document"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        resp = requests.post(f"{API_URL}/upload?session_id={st.session_state.session_id}", files=files)
        if resp.status_code == 200:
            st.success("Indexed successfully!")

# Chat Interface
st.header("Chat Interface")
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask something (RAG / Tools / Direct)...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
        
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            with requests.post(
                f"{API_URL}/chat",
                json={"session_id": st.session_state.session_id, "message": user_input},
                stream=True
            ) as r:
                if r.status_code == 400:
                    err = r.json()
                    st.error(f"Error ({err['error']['type']}): {err['error']['message']}")
                else:
                    for line in r.iter_lines():
                        if line:
                            line_dec = line.decode('utf-8')
                            if line_dec.startswith("data: "):
                                data = json.loads(line_dec[6:])
                                if "error" in data:
                                    st.error(data["error"])
                                elif "content" in data:
                                    full_response += data["content"] # Accumulate streaming tokens
                                    message_placeholder.markdown(full_response + "▌")
                                    
                    message_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
        except Exception as e:
            st.error(f"Backend unavailable: {e}")
