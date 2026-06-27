import uuid
import streamlit as st
from backend.graph import build_graph

def render_session_state() ->None:

    if "graph" not in st.session_state:
        st.session_state["graph"] = build_graph()
        

    if "thread_id" not in st.session_state:
        
        st.session_state["thread_id"] = str(uuid.uuid4())

    
    if "chat_history" not in st.session_state:

        st.session_state["chat_history"] = []


    if "ingested_pdf" not in st.session_state:
        st.session_state["ingested_pdf"] = []
