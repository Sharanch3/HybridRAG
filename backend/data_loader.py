import pymupdf4llm
from typing import List
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter




#CUSTOM CLASS
class _PyMuPDFLoader(BaseLoader):

    def __init__(self, file_path: str, page_chunks: bool = True):
        self.file_path = file_path
        self.page_chunks = page_chunks

    
    def load(self) ->List[Document]:
        
        #one doc per page
        if self.page_chunks:

            pages = pymupdf4llm.to_markdown(doc = self.file_path, page_chunks = self.page_chunks)

            return [
                Document(
                    page_content= page["text"],
                    metadata = {"source": self.file_path, "page": page["metadata"]["page_number"]}
                )

                for page in pages
            ]
        
        #one doc
        else:

            text = pymupdf4llm.to_markdown(doc = self.file_path, page_chunks = False)

            return [Document(page_content= text, metadata= {"source": self.file_path})]





def pdf_loader(file_path: str, chunk_size: int = 900, chunk_overlap: int = 200) ->List[Document]:

    _docs = _PyMuPDFLoader(file_path).load()

    
    _splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separators= ["\n\n", "\n", " ", ""]
    )

    _chunks = _splitter.split_documents(documents= _docs)

    return _chunks






if __name__ ==  "__main__":

    from pathlib import Path

    ROOT_DIR = Path(__file__).parent.parent.resolve()

    chunks = pdf_loader(file_path= (ROOT_DIR / "Openclaw_Research_Report.pdf").as_posix())

    print(len(chunks))

    print(chunks[0].page_content)
    
    

