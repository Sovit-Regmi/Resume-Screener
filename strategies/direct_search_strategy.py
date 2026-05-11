import logging
from typing import List, Optional
from langchain_core.documents import Document

from interfaces import ILLMService
from route_decision import RouteDecision
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class DirectSearchStrategy:
    """
    DESK 3a: THE WORKER (Direct Search)
    Executes a standard RAG pipeline designed for querying a SINGLE candidate.
    Applies exact Metadata Filtering for the candidate's name, utilizes a 
    Hybrid Retriever for semantic/keyword matching, and applies O(1) deduplication.
    """
    def __init__(
        self, 
        retriever,                   
        llm_service: ILLMService     
    ):
        self.retriever = retriever
        self.llm_service = llm_service

    def execute(self, standalone_query: str, chat_history: List, decision: Optional[RouteDecision]) -> str:
        """
        Executes the search using the clean query, hard metadata filters, and deduplication.
        """
        logger.info(f"DirectSearchStrategy executing for: '{standalone_query}'")

        try:
            # 1. PREPARE THE METADATA FILTER (Pre-filtering)
            search_kwargs = {}
            candidate_name = None

            # Safely check if the Router gave us a RouteDecision and an EntityModel
            if decision and decision.entities:
                # Access the Pydantic attribute directly
                candidate_name = decision.entities.candidate_name
                
                # If we have a specific person, lock the database to ONLY their chunks
                if candidate_name and candidate_name.lower() != "unknown":
                    logger.info(f"🔒 Applying Hard Metadata Filter for: {candidate_name}")
                    search_kwargs["filter"] = {"candidate_name": candidate_name}

            # 2. RETRIEVE
            # We pass the filter into the retriever using LangChain's config dictionary.
            # The Hybrid Retriever will now ONLY search inside this candidate's filtered chunks.
            if search_kwargs:
                docs = self.retriever.invoke(
                    standalone_query, 
                    config={"configurable": {"search_kwargs": search_kwargs}}
                )
            else:
                # Fallback to global search if no name was extracted
                logger.info("No candidate name found. Executing global hybrid search.")
                docs = self.retriever.invoke(standalone_query)
            
            # 3. FORMAT & DEDUPLICATE (The Last-Mile Safety Net)
            unique_texts = []
            seen_content = set()
            
            # Protect against Hybrid Retriever overlaps (BM25 and Vector returning the same chunk)
            for doc in docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    if "system_initialization_placeholder" not in doc.page_content:
                        unique_texts.append(doc.page_content)
                        seen_content.add(content_hash)

            # Smart Fallback Message if the Retriever finds nothing
            if not unique_texts:
                if candidate_name:
                    return f"I found the candidate profile for {candidate_name}, but there was no specific info matching your question."
                return "I couldn't find any relevant information in the documents to answer that query."

            # Join the perfectly unique chunks
            context_text = "\n\n---\n\n".join(unique_texts)

            # 4. SYNTHESIZE
            # Send the filtered, deduplicated chunks, the user's query, and history to the LLM
            logger.info(f"Writer: Synthesizing {len(unique_texts)} unique blocks for {candidate_name or 'Global Search'}.")
            
            return self.llm_service.get_text_output(
                template_key=TemplateKey.SYNTHESIS,
                variables={
                    "context": context_text,
                    "question": standalone_query,
                    "chat_history": chat_history
                },
            )
                        
        except Exception as e:
            logger.error(f"Direct Search failed: {e}")
            return "An error occurred while trying to retrieve and synthesize the documents."