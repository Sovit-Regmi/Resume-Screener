import logging
from interfaces import ILLMService, IQueryTransformer, TemplateKey

logger = logging.getLogger(__name__)

class QueryTransformer(IQueryTransformer):
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def transform(self, history: list, user_input: str) -> str:
        if not history:
            return user_input # Fast path if no history exists
            
        try:
            return self.llm_service.get_text_output(
                template_key=TemplateKey.CONDENSE,
                variables={"chat_history": history, "input": user_input}
            )
        except Exception as e:
            logger.error(f"Query transformation failed: {e}")
            return user_input