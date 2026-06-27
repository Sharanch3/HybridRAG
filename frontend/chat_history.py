import streamlit as st


def render_chat_history() ->None:

    for message in st.session_state["chat_history"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Show context expander only for assistant messages
            if message["role"] == "assistant":
                docs = message.get("retrieved_docs", [])

                if docs:
                    with st.expander(f"🔍 Retrieved Context ({len(docs)} chunks)"):
                        for i, doc in enumerate(docs, start=1):
                            source = doc.metadata.get("source", "Unknown")
                            page = doc.metadata.get("page", "?")
                            st.markdown(f"**Chunk {i}** — `{source}` · Page {page}")
                            st.caption(doc.page_content)
                            if i < len(docs):
                                st.divider()

