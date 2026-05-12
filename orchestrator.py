import logging
from typing import Any, Dict
from interfaces import ILLMService, IRouter, IQueryTransformer
from route_decision import RouteDecision

# Strategies
from strategies.cross_reference_strategy import CrossReferenceStrategy
from strategies.direct_search_strategy import DirectSearchStrategy
from strategies.general_chat_strategy import GeneralChatStrategy
from strategies.off_topic_strategy import OffTopicStrategy
from strategies.summarize_strategy import SummarizeStrategy
from strategies.job_match_strategy import JobMatchStrategy # Added New Strategy

logger = logging.getLogger(__name__)

class RAGFacade:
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
        
        # Initialize strategies
        # We pass search_retrieval and llm_service to the new JobMatchStrategy
        self.strategies: Dict = {
            "direct_search": DirectSearchStrategy(search_retrieval, llm_service),
            "off_topic": OffTopicStrategy(llm_service),
            "cross_reference": CrossReferenceStrategy(search_retrieval, llm_service),
            "general_chat": GeneralChatStrategy(llm_service),
            "summarize": SummarizeStrategy(summary_retrieval, llm_service),
            "job_match": JobMatchStrategy(search_retrieval, llm_service) # Map-Reduce Logic
        }

    def process_query(self, user_input: str) -> str:
        # 1. Get History for context
        chat_history = self.memory.get_messages() 
        
        # 2. Transform "Compare him" -> "Compare Sobit Regmi"
        standalone_query = self.transformer.transform(chat_history, user_input) 
        logger.info(f"Standalone Query: {standalone_query}")
        
        # 3. Route with History (Essential for identifying 'entities' from context)
        decision: RouteDecision = self.router.route_query(standalone_query, chat_history)
        
        # 4. Select Strategy (Default to general_chat if route is weird)
        strategy = self.strategies.get(decision.route, self.strategies["general_chat"])
        
        logger.info(f"Executing Strategy: {decision.route} for user input: {user_input[:50]}...")
        
        # 5. Execute with the full decision object (contains our expanded skills/names)
        final_answer = strategy.execute(standalone_query, chat_history, decision)

        # 6. Persistence
        self.memory.save_context(
            inputs={"input": user_input}, 
            outputs={"output": final_answer}
        )
        
        return final_answer