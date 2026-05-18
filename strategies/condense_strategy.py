import logging
from typing import List, Optional
from interfaces import ILLMService
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class QueryTransformer:
    """
    THE RECEPTIONIST (Desk 1):
    Condenses the user's current message and chat history into a single, 
    context-aware 'Standalone Query' that the Agent can process.
    """
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def transform(self, user_input: str, chat_history: List) -> str:
        """
        Rewrites the query to be standalone. 
        Example: 'What about her?' -> 'What are Susma's skills?'
        """
        try:
            logger.info("Transformer: Creating standalone query from conversation context.")
            
            # We use the 'CONDENSE' template. 
            # Note: This should ideally use your faster/smaller model (e.g., Llama 8B)
            # to keep the initial response time low.
            refined_query = self.llm_service.get_text_output(
                template_key=TemplateKey.CONDENSE,
                variables={
                    "input": user_input,
                    "chat_history": chat_history
                }
            )
            
            return refined_query.strip()
            
        except Exception as e:
            logger.error(f"Query transformation failed: {e}")
            # Safe Fallback: Return raw input so the pipeline doesn't break
            return user_input