import logging
from typing import Any, Dict, List, Optional
from interfaces import ILLMService, IQueryTransformer

from route_decision import RouteDecision
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)


class QueryTransformer:
    """
    THE RECEPTIONIST (Desk 1):
    Uses the universal LLM Service to refine or transform user queries.
    """
    def __init__(self, llm_service: ILLMService):
        # We now inject the Service, not the raw LangChain model
        self.llm_service = llm_service

    def transform(self, template_key: TemplateKey, user_input: str,chat_history: List,decision: Optional[RouteDecision]) -> str:
        """
        Delegates the transformation to the LLM Service using a pre-compiled template key.
        """
        try:
            logger.info(f"Transformer: Refining query using template '{template_key}'")
            
            # We call the service and tell it to use the 'Fast' model (8B)
            # because Desk 1 needs to be snappy and cheap.
            refined_query = self.llm_service.get_text_output(
                template_key=TemplateKey.CONDENSE,
                variables={
                    "input" : user_input,
                    "chat_history": chat_history
                    
                }
            )
            
            return refined_query.strip()
            
        except Exception as e:
            logger.error(f"Query transformation failed: {e}")
            # Safe Fallback: Return the raw input if the LLM fails
            return user_input