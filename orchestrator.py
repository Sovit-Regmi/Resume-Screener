import logging
from typing import Any, Dict
from interfaces import ILLMService, IRouter, IQueryTransformer, IStrategy
from route_decision import RouteDecision

from strategies.cross_reference_strategy import CrossReferenceStrategy
from strategies.direct_search_strategy import DirectSearchStrategy
from strategies.general_chat_strategy import GeneralChatStrategy
from strategies.off_topic_strategy import OffTopicStrategy
from strategies.summarize_strategy import SummarizeStrategy

logger = logging.getLogger(__name__)

class RAGFascade:
    def __init__(
        self,
        transformer: IQueryTransformer,
        router: IRouter,
        search_retrieval: Any,
        summary_retrieval: Any,
        llm_service: ILLMService,       
        memory: Any                     
    ):
        self.transformer = transformer
        self.router = router
        self.memory = memory
        
        self.strategies : Dict = {
            "direct_search": DirectSearchStrategy(search_retrieval, llm_service),
            "off_topic": OffTopicStrategy(llm_service),
            "cross_reference": CrossReferenceStrategy(search_retrieval, llm_service),
            "general_chat": GeneralChatStrategy(llm_service),
            "summarize": SummarizeStrategy(summary_retrieval, llm_service)
        }

    def process_query(self, user_input: str) -> str:
        chat_history = self.memory.get_messages() 
        
        standalone_query = self.transformer.transform(chat_history, user_input) 
        decision: RouteDecision = self.router.route_query(standalone_query)
        print(f"standalone query is {standalone_query}")
        
        strategy = self.strategies.get(decision.route, self.strategies["off_topic"])
        final_answer = strategy.execute(standalone_query,chat_history,decision)

        self.memory.save_context(inputs={"input": user_input}, outputs={"output": final_answer})
        return final_answer