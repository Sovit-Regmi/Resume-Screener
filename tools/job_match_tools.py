from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class JobMatchInput(BaseModel):
    job_description: str = Field(
        description="The full job description, role, or broad requirements to match against."
    )
    candidate_names: List[str] = Field(
        default_factory=list,
        description="Optional: A specific list of candidates to evaluate. Leave empty to search everyone."
    )

def build_job_match_tool(strategy, memory):
    """
    Factory to manufacture the Job Match (Judge) Tool.
    """
    @tool("job_match", args_schema=JobMatchInput)
    def job_match_tool(job_description: str, candidate_names: Optional[List[str]] = None):
        """
        Use this tool to find and rank the best candidates for a specific role 
        or to evaluate specific candidates against a job description.
        """
        return strategy.execute(
            query=job_description,
            candidate_names=candidate_names,
            chat_history=memory.get_messages()
        )
    
    return job_match_tool