import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from backend.data_loader import pdf_loader
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from backend.custom_class import MyBM25Retriever, MyEnsembleRetriever
load_dotenv()


ROOT_DIR = Path(__file__).parent.parent.resolve()


_vs_instance: Chroma | None = None

_bm25_instance: MyBM25Retriever | None = None



def _get_vector_store() -> Chroma:
    """Create (or return) the singleton Chroma instance."""
    
    global _vs_instance

    if _vs_instance is None:

        base_embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        
        _vs_instance = Chroma(
            collection_name="pdfs",
            embedding_function=base_embeddings,
            persist_directory=(ROOT_DIR / "vector_store").as_posix(),
            create_collection_if_not_exists=True,
        )

    return _vs_instance




def _get_bm25() ->MyBM25Retriever:
    """Return the singleton BM25 retriever."""

    global _bm25_instance

    if _bm25_instance is None:

        vs = _get_vector_store()

        data = vs.get(include=["documents", "metadatas"])

        docs = [
            Document(
                page_content= text,
                metadata = metadata or {}
            )

            for text, metadata in zip(data["documents"], data["metadatas"])
        ]


        _bm25_instance = MyBM25Retriever(docs= docs, k= 3)

        
    return _bm25_instance




def ingest_to_vs(file_path: str) -> None:
    """Parse a PDF and add its chunks to the vector store."""

    global _bm25_instance
    
    docs = pdf_loader(file_path=file_path)
    
    vs = _get_vector_store()
    
    vs.add_documents(documents=docs)

    #Reset to pull fresh data
    _bm25_instance = None




def get_retriever() -> MyEnsembleRetriever:
    """
    Return sparce and dense represenataion retrieval. Hybrid search
    
    """
    
    vs = _get_vector_store()
    
    mmr_retriever = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 15, "lambda_mult": 0.4},
    )

    bm25_retriever = _get_bm25()

    return MyEnsembleRetriever(
        retrievers= [mmr_retriever, bm25_retriever],
        weights= [0.6, 0.4],
        k = 3
    )