# orchestrator.py
import logging
from typing import Any, List

from interfaces import ILLMService, IQueryTransformer
# Strategies
from prompts.chat_prompts import CHAT_SYSTEM_PROMPT
from strategies.direct_search_strategy import DirectSearchStrategy
from strategies.summarize_strategy import SummarizeStrategy
from strategies.cross_reference_strategy import CrossReferenceStrategy
from strategies.job_match_strategy import JobMatchStrategy
# Tool Factories
from tools.direct_search_tools import build_direct_search_tool
from tools.summarize_tools import build_summarize_tool
from tools.cross_reference_tools import build_cross_reference_tool
from tools.job_match_tools import build_job_match_tool

logger = logging.getLogger(__name__)

class RAGFacade:
    """
    THE CONDUCTOR: 
    Coordinates the Query Transformer, Agentic Tool Selection, 
    and Strategy Execution to provide a seamless user experience.
    """
    def __init__(
        self,
        transformer: IQueryTransformer,
        search_retrieval: Any,
        summary_retrieval: Any,
        llm_service: ILLMService,       
        memory: Any                     
    ):
        self.transformer = transformer
        self.memory = memory
        self.llm_service = llm_service
        
        # 1. INITIALIZE STRATEGIES (The Kitchen)
        self.direct_search_strategy = DirectSearchStrategy(search_retrieval, llm_service)
        self.summarize_strategy = SummarizeStrategy(summary_retrieval, llm_service)
        self.cross_ref_strategy = CrossReferenceStrategy(search_retrieval, llm_service)
        self.job_match_strategy = JobMatchStrategy(search_retrieval, llm_service)
        
        # 2. MANUFACTURE TOOLS (The Waiters)
        # We inject both the strategy and memory into the tools via factories
        self.tools = [
            build_direct_search_tool(self.direct_search_strategy, self.memory),
            build_summarize_tool(self.summarize_strategy, self.memory),
            build_cross_reference_tool(self.cross_ref_strategy, self.memory),
            build_job_match_tool(self.job_match_strategy, self.memory)
        ]
        
        # 3. INITIALIZE AGENT LLM
        # This LLM is now "tool-aware" and can decide which strategy to run
        self.agent_llm = self.llm_service.get_agent_llm(self.tools)

    def process_query(self, user_input: str) -> str:
        """
        The main pipeline: Transform -> Decide -> Execute -> Save.
        """
        try:
            # A. CONTEXTUALIZATION (Handle pronouns like 'What about him?')
            chat_history = self.memory.get_messages() 
            standalone_query = self.transformer.transform(user_input=user_input,chat_history=chat_history) 
            logger.info(f"Orchestrator: Processing standalone query -> {standalone_query}")
            
            # B. AGENT DECISION
            # The LLM chooses a tool or responds with normal text (chitchat)
            ai_message = self.agent_llm.invoke([
                ("system", CHAT_SYSTEM_PROMPT),
                ("human", standalone_query)
            ])

            # C. TOOL EXECUTION
            if ai_message.tool_calls:
                # We execute the first tool call suggested by the agent
                tool_call = ai_message.tool_calls[0]
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                logger.info(f"Agent Action: Calling tool '{tool_name}' with args: {tool_args}")
                
                # Retrieve the tool from our list and invoke it
                selected_tool = next(t for t in self.tools if t.name == tool_name)
                final_answer = selected_tool.invoke(tool_args)
            else:
                # Fallback for chitchat or when the agent decides no tool is needed
                logger.info("Agent Action: Providing a native text response.")
                final_answer = ai_message.content

            # D. PERSISTENCE
            # Save the turn to memory so the transformer can use it for the next message
            self.memory.save_context(
                inputs={"input": user_input}, 
                outputs={"output": final_answer}
            )
            
            return final_answer

        except Exception as e:
            logger.error(f"Orchestrator Error: {e}")
            return "I apologize, but I encountered an internal error while processing your request."