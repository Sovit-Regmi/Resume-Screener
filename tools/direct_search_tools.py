
from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.tools import tool

class DirectSearchInput(BaseModel):
    query: str = Field(description="The specific question being asked (e.g., 'Does the candidate have Python experience?' or 'What is their education?')")
    candidate_name: str = Field(description="The name of the specific candidate to search for. Must be provided.")
    skills: List[str] = Field(
        default_factory=list,
        description="Any specific technical skills or technologies mentioned in the query (e.g., ['Python', 'AWS']). Leave empty if none."
    )


# 2. The Factory Function
def build_direct_search_tool(strategy,memory):
    """
    A factory that injects the initialized strategy into the tool.
    """
    @tool("direct_search", args_schema=DirectSearchInput)
    def direct_search_tool(query: str, candidate_name: str, skills: Optional[List[str]] = None):
        """
        Use this tool to search for specific factual information, skills, 
        or experience about ONE specific candidate.
        """
        names_list = [candidate_name] 

        # We can use the injected 'strategy' right here!
        return strategy.execute(
            query=query, 
            candidate_names=names_list, 
            skills=skills,
            chat_history=memory.get_messages()
        )
    
    return direct_search_tool