from typing import TypedDict, Annotated, List
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages




class RAGState(TypedDict):

    messages: Annotated[List[BaseMessage], add_messages]
    
    query: str

    retrieved_docs: List[Document] | None
    
    context: str | None
    
    answer: str | None

