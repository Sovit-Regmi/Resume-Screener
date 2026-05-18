# tools/cross_reference_tool.py
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class CompareInput(BaseModel):
    query: str = Field(
        description="The specific comparison question (e.g., 'Compare their Python experience')."
    )
    candidate_names: List[str] = Field(
        description="A list containing exactly TWO OR MORE candidate names to compare."
    )
    skills: List[str] = Field(
        default_factory=list, 
        description="Specific technical skills to focus the comparison on. Leave empty if none."
    )

def build_cross_reference_tool(strategy, memory):
    """
    Factory to manufacture the Cross-Reference (Comparison) Tool.
    """
    @tool("compare_candidates", args_schema=CompareInput)
    def compare_tool(query: str, candidate_names: List[str], skills: Optional[List[str]] = None):
        """
        Use this tool strictly when asked to COMPARE two or more specific candidates 
        regarding their skills, experience, or fit.
        """
        return strategy.execute(
            standalone_query=query, 
            chat_history=memory.get_messages(),
            # Your existing strategy logic uses the 'decision' object; 
            # we will refactor the strategy to accept these directly next.
            candidate_names=candidate_names,
            skills=skills or []
        )
    
    return compare_tool