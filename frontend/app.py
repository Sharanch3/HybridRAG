import streamlit as st
from frontend.sidebar import render_sidebar
from langchain_core.messages import HumanMessage
from frontend.front_page import render_front_page
from frontend.page_config import render_pageconfig
from frontend.chat_history import render_chat_history
from frontend.sesssion_state import render_session_state



def main():

    render_pageconfig()

    render_session_state()

    render_sidebar()

    render_front_page()

    render_chat_history()  

        
    user_input = st.chat_input(placeholder="Ask me anything...")

    if user_input:

        CONFIG = {'configurable': {'thread_id': st.session_state["thread_id"]}}

        #Display User Input
        with st.chat_message("user"):
            st.write(user_input)

        #Persist User Input
        st.session_state["chat_history"].append({'role': 'user', 'content': user_input})


        #Display AI Response
        with st.chat_message("assistant"):
            
            with st.spinner("Thinking..."):
                
                result = st.session_state["graph"].invoke(
                    {"messages": [HumanMessage(content= user_input)]},
                    config = CONFIG
                )

                response = result.get("answer", "")

            
            st.markdown(response)

            #Persist AI response
            st.session_state["chat_history"].append({'role':'assistant', 'content': response})




if __name__ == "__main__":
    
    main()






