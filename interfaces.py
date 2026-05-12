from typing import List, Optional, Protocol, Type, Any, Dict
from route_decision import RouteDecision
from enum import Enum

class TemplateKey(str, Enum):
    CHAT = "chat"
    CONDENSE = "condense"
    SYNTHESIS = "synthesis"
    SUMMARY = "summary"
    OFF_TOPIC = "off_topic"
    CROSS_REFERENCE = "cross_reference"
    ROUTE = "route"
    EXTRACT_IDENTITY = "extract_entity"


class IMemory(Protocol):
    def get_messages(self) -> List[Dict]:
        """Retrieves the chat history."""
        ...
        
    def save_context(self, inputs: Dict, outputs: Dict) -> None:
        """Saves the latest turn to history."""
        ...

class IStrategy(Protocol):
    def execute(self, standalone_query: str, chat_history: List,decision: Optional[RouteDecision]) -> str:
        """Every worker strategy MUST have this method."""
        ...

class ILLMService(Protocol):
    def get_structured_output(self, template_key: TemplateKey, variables: Dict[str, Any], response_schema: Type[Any]) -> Any:
        ...
        
    def get_text_output(self, template_key: TemplateKey, variables: Dict[str, Any]) -> str:
        ...

class IQueryTransformer(Protocol):
    def transform(self, history: list, user_input: str) -> str:
        ...

class IRouter(Protocol):
    def route_query(self, standalone_query: str) -> RouteDecision:
        ...