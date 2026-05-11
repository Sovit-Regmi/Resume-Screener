import logging
from typing import List, Optional
from langchain_core.documents import Document

from interfaces import ILLMService
from route_decision import RouteDecision
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class CrossReferenceStrategy:
    """
    DESK 3b: THE RECRUITER (Cross-Reference)
    Orchestrates multi-entity retrieval, deduplication, and comparative analysis
    using strict metadata filters across the candidate pool.
    """
    def __init__(
        self, 
        retriever,                    # The Compression Retriever
        llm_service: ILLMService      # The Universal Tool
    ):
        self.retriever = retriever
        self.llm_service = llm_service
    
    def execute(self, standalone_query: str, chat_history: List, decision: Optional[RouteDecision]) -> str:
        """
        Executes using the clean query and the entities extracted by the Router.
        """
        logger.info("CrossReferenceStrategy: Initiating multi-entity search...")
        raw_documents: List[Document] = []
        
        try:
            # 1. BUILD METADATA FILTERS (The Filter Net)
            search_kwargs = {}
            filters = []

            if decision and decision.entities:
                # Add Location
                if decision.entities.location:
                    filters.append({"location": {"$eq": decision.entities.location}})
                
                # Add Seniority
                if decision.entities.seniority:
                    filters.append({"seniority": {"$eq": decision.entities.seniority}})

                # Add Skills (Require the chunks to have these skills)
                if decision.entities.skills:
                    for skill in decision.entities.skills:
                        filters.append({"skills": {"$in": [skill]}})

            # Combine filters safely
            if len(filters) > 1:
                search_kwargs["filter"] = {"$and": filters}
            elif len(filters) == 1:
                search_kwargs["filter"] = filters[0]

            # 2. RETRIEVE
            if search_kwargs:
                logger.info(f"Cross-Reference: Applying filters: {search_kwargs}")
                # Search using the standalone query, but STRICTLY within the filtered pool
                raw_documents = self.retriever.invoke(
                    standalone_query,
                    config={"configurable": {"search_kwargs": search_kwargs}}
                )
            else:
                logger.info(f"Cross-Reference: Fetching context for: '{standalone_query}' (No filters)")
                raw_documents = self.retriever.invoke(standalone_query)

            # 3. ENHANCED DEDUPLICATION (Your brilliant hash logic!)
            unique_texts = []
            seen_content = set()
            
            for doc in raw_documents:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    if "system_initialization_placeholder" not in doc.page_content:
                        unique_texts.append(doc.page_content)
                        seen_content.add(content_hash)

            if not unique_texts:
                return "I couldn't find candidates in the database matching those specific requirements to cross-reference."

            # Join with distinct separators since these might be from completely different resumes
            context_text = "\n\n---\n\n".join(unique_texts)

            # 4. THE SYNTHESIS STEP
            logger.info(f"Writer: Comparing {len(unique_texts)} unique blocks.")
            
            # Use the correct template and PASS THE CONTEXT!
            return self.llm_service.get_text_output(
                template_key=TemplateKey.CROSS_REFERENCE, # Fixed typo
                variables={
                    "context": context_text,         # CRITICAL: Pass the deduplicated documents
                    "question": standalone_query,    # Changed to match standard template keys
                    "chat_history": chat_history
                }
            )
            
        except Exception as e:
            logger.error(f"Cross-Reference execution failed: {e}")
            return "An error occurred while attempting to compare the candidate pool."