import logging
from typing import List, Dict
from interfaces import IMemory

# The messy LangChain imports stay trapped in this file!
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

class LangChainMemoryAdapter(IMemory):
    """
    Wraps LangChain's advanced summary memory so it perfectly matches 
    our standard IMemory interface.
    """
    def __init__(self, llm: BaseChatModel, max_token_limit: int = 1000):
        # We initialize the powerful LangChain tool here
        self.lc_memory = ConversationSummaryBufferMemory(
            llm=llm,
            max_token_limit=max_token_limit,
            return_messages=True
        )

    def get_messages(self) -> List[Dict]:
        """
        Translates LangChain's AIMessage/HumanMessage objects 
        into standard Python dictionaries.
        """
        try:
            # 1. Ask LangChain to do its complex summarization math
            memory_vars = self.lc_memory.load_memory_variables({})
            lc_messages = memory_vars.get("history", [])

            # 2. Translate LangChain objects back to standard Python dictionaries
            standard_history = []
            for msg in lc_messages:
                # If it's a summary, LangChain makes it a SystemMessage
                role = msg.type 
                standard_history.append({"role": role, "content": msg.content})

            return standard_history

        except Exception as e:
            logger.error(f"Failed to load LangChain memory: {e}")
            return []

    def save_context(self, inputs: Dict, outputs: Dict) -> None:
        """
        Translates standard Python dictionaries into LangChain's format.
        """
        try:
            # LangChain's save_context naturally takes dictionaries, 
            # so we just pass our inputs and outputs right through!
            self.lc_memory.save_context(
                {"input": inputs.get("input", "")}, 
                {"output": outputs.get("output", "")}
            )
        except Exception as e:
            logger.error(f"Failed to save to LangChain memory: {e}")