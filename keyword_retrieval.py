# services/keyword_retrieval.py
from typing import List, Any, Optional
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from pydantic import PrivateAttr
# Add this import at the top
from langchain_core.callbacks import CallbackManagerForRetrieverRun

class BM25Retriever(BaseRetriever):
    # 1. Define 'corpus' as a public field. 
    # Pydantic will automatically create the __init__(corpus=...) for you.
    corpus: List[str]
    
    # 2. Use PrivateAttr for the BM25 object. 
    # This prevents Pydantic from trying to validate the complex BM25 object.
    _bm25: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        """This runs automatically after the object is created."""
        self._build_index()

    def _build_index(self):
        """Builds or rebuilds the BM25 index from the current corpus."""
        if self.corpus:
            tokenized_corpus = [doc.split(" ") for doc in self.corpus]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def update_index(self, new_texts: List[str]):
        """Your custom dynamic update logic."""
        self.corpus.extend(new_texts)
        self._build_index()

    def _get_relevant_documents(self, query: str,top_k:int = 5,*,run_manager: Optional[CallbackManagerForRetrieverRun] = None,
        **kwargs: Any) -> List[Document]:
        """Internal method called by LangChain's .invoke()."""
        if self._bm25 is None:
            return []
            
        tokenized_query = query.split(" ")
        # Get top 5 results from BM25
        results = self._bm25.get_top_n(tokenized_query, self.corpus, n=top_k)
        
        # Wrap the strings in LangChain Document objects
        return [Document(page_content=doc) for doc in results]