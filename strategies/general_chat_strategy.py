import logging
from typing import List, Optional

# We only need the universal service!
from interfaces import ILLMService
from route_decision import RouteDecision

# Import the pre-built Template Object
from prompts.chat_prompts import CHAT_SYSTEM_PROMPT 

logger = logging.getLogger(__name__)
from services.grok_llm_service import TemplateKey

class GeneralChatStrategy:
    """
    DESK 3: THE WORKER (General Chat)
    Strategy for handling casual conversation, greetings, and meta-questions.
    """
    
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def execute(self, standalone_query,chat_history: List,decision: Optional[RouteDecision]) -> str:
        """
        Executes using the clean query provided by the Orchestrator.
        No memory injection or history rewriting needed here!
        """
        logger.info(f"General Chat: Generating response for: '{standalone_query}'")
        
        try:
       
            return self.llm_service.get_text_output(
                template_key= TemplateKey.CHAT,
                variables={
                    "query":standalone_query,
                    "chat_history": chat_history
                }
            )
            
        except Exception as e:
            logger.error(f"General chat generation failed: {e}")
            return "I'm having a little trouble processing that right now. Is there a specific resume or skill you'd like to ask about?"