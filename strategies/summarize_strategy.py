import logging
from typing import List, Optional
from interfaces import ILLMService
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class SummarizeStrategy:
    """
    DESK 3: THE WORKER (Summarization)
    Executes a broad retrieval (High K) and generates a structured executive summary.
    Now optimized for Tool Calling with strict identity filtering.
    """
    def __init__(
        self,
        retriever,                    # Your Summary Ensemble (High K, e.g., k=100)
        llm_service: ILLMService      # The Universal Tool
    ):
        self.retriever = retriever
        self.llm_service = llm_service
    
    def execute(
        self, 
        standalone_query: str, 
        candidate_name: str, 
        chat_history: Optional[List] = None
    ) -> str:
        """
        Executes a broad-context summary for a specific candidate.
        """
        logger.info(f"Executing Summary for: '{candidate_name}'")
        
        history = chat_history or []
        
        try:
            # 1. METADATA FILTER SETUP
            # We enforce a hard filter so the broad retrieval ONLY pulls chunks 
            # belonging to the requested candidate.
            clean_name = candidate_name.strip().title()
            search_kwargs = {"filter": {"candidate_name": clean_name}}

            # 2. THE RETRIEVAL STEP
            # Uses the High-K retriever to get as much of the resume as possible
            context_chunks = self.retriever.invoke(
                standalone_query,
                config={"configurable": {"search_kwargs": search_kwargs}}
            )
            
            if not context_chunks:
                return f"I couldn't find any documents for {clean_name} in the database."

            # 3. VERIFICATION & CLEANING
            # Ensure the chunks actually belong to the candidate (Bouncer logic)
            valid_texts = []
            for doc in context_chunks:
                doc_name = str(doc.metadata.get("candidate_name", "")).strip().title()
                if clean_name in doc_name and "system_initialization_placeholder" not in doc.page_content:
                    valid_texts.append(doc.page_content)

            if not valid_texts:
                return f"Verification failed: No verified resume chunks found for {clean_name}."

            # 4. DEDUPLICATION
            # Summary retrievers often pull overlapping parents/children; we must de-duplicate.
            unique_texts = []
            seen = set()
            for text in valid_texts:
                if text not in seen:
                    unique_texts.append(text)
                    seen.add(text)

            full_context = "\n\n---\n\n".join(unique_texts)

            # 5. THE SYNTHESIS STEP
            logger.info(f"Synthesizing executive summary from {len(unique_texts)} verified chunks.")
            
            return self.llm_service.get_text_output(
                template_key=TemplateKey.SUMMARY,
                variables={
                    "context": full_context,
                    "question": standalone_query,
                    "chat_history": history
                }
            )

        except Exception as e:
            logger.error(f"Summarization execution failed: {e}")
            return f"An error occurred while generating the summary for {candidate_name}."