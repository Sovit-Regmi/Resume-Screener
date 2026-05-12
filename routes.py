import logging
from typing import List
from interfaces import ILLMService, IRouter, TemplateKey
from route_decision import RouteDecision

logger = logging.getLogger(__name__)

class SemanticRouting(IRouter):
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def route_query(self, standalone_query: str, chat_history: List = None) -> RouteDecision: # type: ignore
        try:
            # LangChain's MessagesPlaceholder expects the key name 
            # defined in ChatPromptTemplate.from_messages
            variables = {
                "query": standalone_query,
                "chat_history": chat_history or [] 
            }

            response = self.llm_service.get_structured_output(
                template_key=TemplateKey.ROUTE,
                variables=variables,
                response_schema=RouteDecision
            )
            
            logger.info(f"Router Decision: {response.route} | Reasoning: {response.reasoning}")
            return response
            
        except Exception as e:
            logger.error(f"Routing failed: {e}")
            return RouteDecision(
                route="general_chat", 
                reasoning=f"Router failure: {str(e)}"
            )