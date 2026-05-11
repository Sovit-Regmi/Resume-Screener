import logging
from types import SimpleNamespace
from typing import Optional

# Infrastructure & Third-Party
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryStore 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever, ParentDocumentRetriever

# Your Internal Modules
from config import AppSettings 
from vector_store import ChromaVectorStore
from keyword_retrieval import BM25Retriever
from memory import LangChainMemoryAdapter

from ingestion.ingestion_pipeline import CandidateIngestionPipeline

# The New Linear Pipeline Components!
from services.grok_llm_service import GroqLLMService
from query_transformer import QueryTransformer
from routes import SemanticRouting
from orchestrator import RAGFascade

logger = logging.getLogger(__name__)

class AppContainer:
    """
    THE BOOTSTRAPPER:
    Initializes all configurations, databases, and LLM services, 
    and wires them together using Dependency Injection.
    """
    def __init__(self, settings: Optional[AppSettings] = None):
        self.settings = settings or AppSettings()
        try:
            self._init_infrastructure()
            self._init_retrieval()
            self._init_orchestration()
        except Exception as e:
            logger.critical(f"Bootstrapping failed: {e}")
            raise

    def _init_infrastructure(self):
        """Step 1: Boot up basic models, embeddings, and services."""
        logger.info("Initializing Infrastructure...")
        
        # 1. Embeddings & Vector DB
        self.embedder = HuggingFaceEmbeddings(
            model_name=self.settings.embedding.model_name,
            encode_kwargs={'batch_size': self.settings.embedding.batch_size}
        )
        self.vector_store = ChromaVectorStore(self.settings.db, embedder=self.embedder)
        
        # 2. Reranker
        self.cross_encoder = HuggingFaceCrossEncoder(model_name=self.settings.reranker.model_name)
        self.compressor = CrossEncoderReranker(
            model=self.cross_encoder, 
            top_n=self.settings.reranker.top_n
        )
        
      
       

        # B. Boot the wrapper Service (Desk 3 Tooling)
        self.llm_service = GroqLLMService(self.settings.groq)
        self.transformer = QueryTransformer(llm_service=self.llm_service)
        

        
        # C. Inject the Service into the Router (Desk 2)
        self.router = SemanticRouting(llm_service=self.llm_service)

    def _init_retrieval(self):
        """Step 2: Wire up the complex hybrid retrieval pipeline."""
        logger.info("Initializing Retrieval Pipeline...")

        self.docstore = InMemoryStore()
        # Initialize Memory!
        self.memory = LangChainMemoryAdapter(self.llm_service._fast_llm
        , 
        max_token_limit=1000  # Summarize everything older than ~750 words
    )
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.parent_splitter.chunk_size,
            chunk_overlap=self.settings.parent_splitter.chunk_overlap
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.child_splitter.chunk_size,
            chunk_overlap=self.settings.child_splitter.chunk_overlap
        )
        
        self.search_parent_retriever = ParentDocumentRetriever(
            vectorstore=self.vector_store.vector_store, 
            docstore=self.docstore,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
            search_kwargs={"k": self.settings.retrieval.retriever_k} 
        )

        self.summary_parent_retriever = ParentDocumentRetriever(
            vectorstore=self.vector_store.vector_store, 
            docstore=self.docstore,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
            search_kwargs={"k": self.settings.retrieval.summary_k}
        )
        
        all_parent_docs = list(self.docstore.store.values())
        effective_corpus = [doc.page_content for doc in all_parent_docs if doc]
        
        if not effective_corpus:
            logger.info("Initializing BM25 with placeholder (Database is empty).")
            effective_corpus = ["system_initialization_placeholder"]
        
        self.bm25_retriever = BM25Retriever(corpus=effective_corpus)

        # Search Ensemble + Reranking
        self.search_ensemble_retriever = EnsembleRetriever(
            retrievers=[self.search_parent_retriever, self.bm25_retriever],
            weights=self.settings.retrieval.ensemble_weights 
        )
        self.compression_retriever = ContextualCompressionRetriever(
            base_compressor=self.compressor, 
            base_retriever=self.search_ensemble_retriever
        )

        # Summary Ensemble (No Reranking Needed)
        self.summary_ensemble_retriever = EnsembleRetriever(
            retrievers=[self.summary_parent_retriever, self.bm25_retriever],
            weights=self.settings.retrieval.ensemble_weights 
        )

    def _init_orchestration(self):
        """Step 3: Build the final user-facing routers and pipelines."""
        logger.info("Initializing Orchestration...")
        
        self.pipeline = CandidateIngestionPipeline(parent_retriever=self.search_parent_retriever,bm25_retriever=self.bm25_retriever
                                                   ,llm_service=self.llm_service,ledger_path="data/ingestion_layer.json")
        
        # ---------------------------------------------------------
        # NEW: INJECTING EVERYTHING INTO THE MANAGER
        # ---------------------------------------------------------
        self.rag = RAGFascade(
            transformer=self.transformer,     
            router=self.router,               
            search_retrieval=self.compression_retriever, 
            summary_retrieval=self.summary_ensemble_retriever,
            llm_service=self.llm_service,     
            memory=self.memory                
        )
        
        

    def get_app(self) -> SimpleNamespace:
        """Returns the final booted application objects."""
        return SimpleNamespace(
            rag=self.rag,              # Your unified chat entry point
            pipeline=self.pipeline,    # Your ingestion entry point
            vector_store=self.vector_store 
        )