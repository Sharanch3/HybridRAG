import streamlit as st


def render_pageconfig() ->None:

    st.set_page_config(
        page_title= "DocRAG",
        page_icon= "📑",
        layout= "centered"
    )