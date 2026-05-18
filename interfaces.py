from typing import List, Optional, Protocol, Type, Any, Dict
from enum import Enum

class TemplateKey(str, Enum):
    CHAT = "chat"
    CONDENSE = "condense"
    SYNTHESIS = "synthesis"
    SUMMARY = "summary"
    OFF_TOPIC = "off_topic"
    CROSS_REFERENCE = "cross_reference"
   
    EXTRACT_IDENTITY = "extract_entity"

class IMemory(Protocol):
    def get_messages(self) -> List[Dict]:
        """Retrieves the chat history."""
        ...
        
    def save_context(self, inputs: Dict, outputs: Dict) -> None:
        """Saves the latest turn to history."""
        ...

class IStrategy(Protocol):
    """
    Every worker strategy now follows a clean, argument-based signature.
    """
    def execute(
        self, 
        standalone_query: str, 
        candidate_names: Optional[List[str]] = None, 
        skills: Optional[List[str]] = None, 
        chat_history: Optional[List] = None
    ) -> str:
        ...

class ILLMService(Protocol):
    def get_structured_output(self, template_key: TemplateKey, variables: Dict[str, Any], response_schema: Type[Any]) -> Any:
        ...
        
    def get_text_output(self, template_key: TemplateKey, variables: Dict[str, Any]) -> str:
        ...

    def get_agent_llm(self, tools: List[Any]) -> Any:
        """New: Returns an LLM instance with bound tools."""
        ...

class IQueryTransformer(Protocol):
    def transform(self, user_input: str, chat_history: List) -> str:
        ...

