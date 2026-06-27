import os
import uuid
import tempfile
import streamlit as st
from pathlib import Path
from backend.vector_store import ingest_to_vs


def render_sidebar() ->None:

    with st.sidebar:

        st.markdown(body= "### `📑` **DocRAG**")
        st.caption("Chat with your PDF documents using RAG.")

        st.divider()


        #File Uploader
        uploaded_file = st.file_uploader(
            label= "**Upload PDF**",
            accept_multiple_files= False,
            type= ["pdf"]
        )

        button_clicked = st.button(
            label= "Add File",
            type= "primary",
            use_container_width= False,
            disabled= uploaded_file is None
        )
        
        if uploaded_file and button_clicked:

            if uploaded_file.name in st.session_state["ingested_pdf"]:
                st.warning(f"**{uploaded_file.name}** is already loaded.")

            
            else:
                with st.spinner(text= "Processing..."):

                    tmp_path = None

                    try:

                        suffix = Path(uploaded_file.name).suffix
                        with tempfile.NamedTemporaryFile(
                            delete= False,
                            suffix= suffix
                        ) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        ingest_to_vs(file_path= tmp_path)

                        os.unlink(path= tmp_path)

                        st.session_state["ingested_pdf"].append(uploaded_file.name)

                        st.toast(
                            body= f"{uploaded_file.name} added to knowledge base.",
                            icon= "✅",
                            duration= "short"
                        )

                    except Exception as e:
                        st.error(f"Failed to process file: {e}")

                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.unlink(tmp_path)


        #Show Loaded PDF
        if st.session_state["ingested_pdf"]:
            st.divider()
            st.markdown("**`📩` Loaded Documents**")

            for name in st.session_state["ingested_pdf"]:
                st.markdown(f"- `{name}`")


            #Reset Conversation
            st.divider()
            if st.button("🗑️ Clear Document", use_container_width=True):
                st.session_state["chat_history"] = []
                st.session_state["ingested_pdf"] = []
                st.session_state["thread_id"] = str(uuid.uuid4())
                st.rerun()

