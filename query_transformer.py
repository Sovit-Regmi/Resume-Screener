import logging
from typing import List
from interfaces import ILLMService, IQueryTransformer, TemplateKey

logger = logging.getLogger(__name__)

class QueryTransformer(IQueryTransformer):
    def __init__(self, llm_service: ILLMService):
        self.llm_service = llm_service

    def transform(self, user_input: str,chat_history : List) -> str:
        if not chat_history:
            return user_input # Fast path if no history exists
            
        try:
            return self.llm_service.get_text_output(
                template_key=TemplateKey.CONDENSE,
                variables={"chat_history": chat_history, "input": user_input}
            )
        except Exception as e:
            logger.error(f"Query transformation failed: {e}")
            return user_input