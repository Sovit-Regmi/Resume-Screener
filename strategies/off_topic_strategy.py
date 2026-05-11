import logging
from typing import List, Optional
from interfaces import ILLMService
from route_decision import RouteDecision

# Import the pre-built Template Object
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class OffTopicStrategy:
    """
    DESK 3: THE WORKER (Guardrail)
    Handles queries identified as outside the scope of resume/career analysis.
    Uses the universal service to generate a polite, contextual refusal.
    """
    
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def execute(self, standalone_query: str,chat_history: List,decision: Optional[RouteDecision]) -> str:
        """
        Executes using the clean query provided by the Orchestrator.
        """
        logger.warning(f"Off-Topic Guardrail triggered for input: '{standalone_query}'")

        try:
            # Use the universal service to write the polite refusal.
            # use_fast_model=True saves money and latency on rejections!
            return self.llm_service.get_text_output(
                template_key=TemplateKey.OFF_TOPIC,
                variables={
                    "user_input": standalone_query,
                    "chat_history": chat_history
                }
            )
                
            
        except Exception as e:
            logger.error(f"Dynamic guardrail refusal failed: {e}")
            
            # THE 'HARD' GUARDRAIL: Static Fallback
            return (
                "I am specialized in analyzing resumes and job descriptions. "
                "I cannot assist with topics outside of career and recruitment data."
            )