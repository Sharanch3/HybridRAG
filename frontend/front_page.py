import streamlit as st


def render_front_page() ->None:

    st.title("🤖 Document Assistant")

    if not st.session_state["ingested_pdf"]:
        with st.container(border= True):
            st.markdown(
                "Upload a PDF from the sidebar to get started." 
            )
            st.markdown("> Once added, you can ask questions about its contents.")

            st.stop()

            
    if st.session_state["ingested_pdf"]:
        st.caption(
            f"Chatting over: **`{st.session_state["ingested_pdf"]}`**"
        )
    
    st.divider()

    