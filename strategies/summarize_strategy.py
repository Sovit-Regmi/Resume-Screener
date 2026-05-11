import logging
from typing import List, Optional
from langchain_core.documents import Document

# 1. We ONLY need the universal service and the decision contract
from interfaces import ILLMService
from route_decision import RouteDecision

# Make sure to import your summary prompt!
from prompts.summary_prompts import SUMMARY_SYSTEM_PROMPT

logger = logging.getLogger(__name__)
from services.grok_llm_service import TemplateKey

class SummarizeStrategy:
    """
    DESK 3: THE WORKER (Summarization)
    Executes a broad retrieval (High K) and generates a structured executive summary.
    """
    def __init__(
        self,
        retriever,                    # The Summary Ensemble (High K)
        llm_service: ILLMService      # The Universal Tool
    ):
        self.retriever = retriever
        self.llm_service = llm_service
    
    def execute(self, standalone_query: str,chat_history: List,decision: Optional[RouteDecision]) -> str:
        """
        Executes using the CLEAN query provided by the Orchestrator.
        No memory or rewriters needed here!
        """
        logger.info(f"Summarization Search Query: '{standalone_query}'")
        
        try:
            # 1. THE RETRIEVAL STEP
            # Note: The 'retriever' here is your Ensemble with High K (e.g., 20 chunks)
            context_chunks: List[Document] = self.retriever.invoke(standalone_query)
            
            if not context_chunks:
                return "I couldn't find the specific documents requested for summarization."

            # 2. TEXT EXTRACTION & CLEANING
            # Your exact logic here was perfect! Keep it.
            context_texts = [
                doc.page_content for doc in context_chunks 
                if "system_initialization_placeholder" not in doc.page_content
            ]

            if not context_texts:
                return "The document storage appears to be empty or the requested data is missing."

            # Join the massive block of text
            full_context = "\n\n---\n\n".join(context_texts)

            # 3. THE SYNTHESIS STEP
            # The Worker uses the heavy-duty model via the Service
            logger.info(f"Synthesizing executive summary from {len(context_texts)} context blocks.")
            
            return self.llm_service.get_text_output(
            template_key=TemplateKey.SUMMARY,
            variables={
                "context": full_context,
                "question": standalone_query,
                "chat_history": chat_history
            }
        )
        except Exception as e:
            logger.error(f"Summarization execution failed: {e}")
            return "An error occurred while generating the summary. Please try again."