import sqlite3
from typing import List
from backend.state import RAGState
from backend.base_model import base_model
from langchain_core.documents import Document
from backend.vector_store import get_retriever
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.prompts import ChatPromptTemplate



_conn = sqlite3.connect(database= "chatbot.db", check_same_thread= False)

_checkpointer = SqliteSaver(conn=_conn)


#NODES-
def retriever_node(state: RAGState) ->dict:

    query = state["messages"][-1].content

    retriever = get_retriever()

    docs: List[Document] = retriever.invoke(query)

    context = "\n".join(
        f"Doc:{i}\n{doc.page_content}"
        for i, doc in enumerate(docs, start= 1)
    )


    return {
        "query": query,

        "retrieved_docs": docs,
        
        "context": context
    }




def generate_node(state: RAGState) ->dict:

    query = state.get("query")

    context = state.get("context") or ""

    
    prompt = ChatPromptTemplate.from_messages([
        ("system",
        "You are a helpful assistant that answers questions based on the provided document context.Use ONLY the context below to answer the question. If the answer is not in the context, say so clearly.\n\nContext:\n{context}"),

        ("human", "{query}")
    ])

    
    response = (prompt | base_model).invoke({"context": context, "query": query})


    return{
        "answer": response.content
    }



#GRAPH-
def build_graph():

    graph = StateGraph(state_schema= RAGState)

    graph.add_node("retrieve", retriever_node)
    graph.add_node("generate", generate_node)


    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    

    return graph.compile(checkpointer = _checkpointer)




if __name__ == "__main__":

    from pathlib import Path

    ROOT_DIR = Path(__file__).parent.parent.resolve()

    chatbot = build_graph()

    print(f"Graph compiled with nodes: {list(chatbot.get_graph().nodes)}")

    output_path = ROOT_DIR / "architecture/graph.png"
    output_path.write_bytes(chatbot.get_graph().draw_mermaid_png())
    print(f"Graph diagram saved to {output_path}")