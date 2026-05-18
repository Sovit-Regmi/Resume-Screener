# tools/summarize_tool.py
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class SummarizeInput(BaseModel):
    query: str = Field(
        description="The specific summarization request (e.g., 'Tell me about Sobit' or 'Give me a summary of his career')."
    )
    candidate_name: str = Field(
        description="The name of the candidate to summarize. Must be a single name."
    )

def build_summarize_tool(strategy, memory):
    """
    Factory to manufacture the Summarize Tool.
    """
    @tool("summarize_candidate", args_schema=SummarizeInput)
    def summarize_tool(query: str, candidate_name: str):
        """
        Use this tool to generate a broad, high-level executive summary of a 
        candidate's entire profile. Do not use for specific factual questions.
        """
        return strategy.execute(
            standalone_query=query, 
            candidate_name=candidate_name,
            chat_history=memory.get_messages()
        )
    
    return summarize_tool