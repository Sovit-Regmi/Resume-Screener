import logging
from typing import List

from config import DatabaseConfig
from langchain_chroma import Chroma

logger = logging.getLogger(__name__)

class ChromaVectorStore:
    def __init__(self, db_config: DatabaseConfig, embedder):
        try:
            # 1. LangChain takes over! We pass the embedder directly in.
            self.vector_store = Chroma(
                collection_name=db_config.collection_name,
                persist_directory=db_config.path,
                embedding_function=embedder 
            )
            logger.info(f"Connected to LangChain Chroma wrapper at {db_config.path}")
        except Exception as e:
            logger.error(f"Failed to initialize Chroma wrapper: {e}")
            raise

    def is_empty(self) -> bool:
        # The wrapper's ._collection gives us access to the underlying count
        return self.vector_store._collection.count() == 0

    def get_all_documents(self) -> List[str]:
        """Fetches all raw text strings currently stored in the DB."""
        results = self.vector_store.get()
        documents = results.get("documents")
        return documents if documents is not None else []

    def contains_file(self, filename: str) -> bool:
        """Checks if a specific file exists via metadata filtering."""
        try:
            # We search for any record where the 'source' metadata matches
            result = self.vector_store.get(
                where={"source": filename},
                limit=1
            )
            return len(result['ids']) > 0
        except Exception as e:
            logger.warning(f"Metadata check failed for {filename}: {e}")
            return False
