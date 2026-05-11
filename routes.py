import logging
from interfaces import ILLMService, IRouter, TemplateKey
from route_decision import RouteDecision

logger = logging.getLogger(__name__)

class SemanticRouting:
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def route_query(self, standalone_query: str) -> RouteDecision:
        try:
            response =  self.llm_service.get_structured_output(
                template_key=TemplateKey.ROUTE,
                user_input=standalone_query,
                response_schema=RouteDecision
            )
            print(f"response from router is {response.entites}")
            return response
        except Exception as e:
            logger.error(f"Routing failed: {e}")
            return RouteDecision(route="off_topic", extracted_entities=[], reasoning="Fallback")