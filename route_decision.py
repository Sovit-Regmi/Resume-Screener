from pydantic import BaseModel, Field
from typing import Literal, Optional, List

class EntityModel(BaseModel):
    """
    The structured 'Nouns' found in a query. 
    This allows the Strategy to perform exact Metadata Filtering.
    """
    candidate_name: Optional[str] = Field(
        default=None, 
        description="The full name of a candidate mentioned in the query."
    )
    skills: List[str] = Field(
        default_factory=list, 
        description="Programming languages, frameworks, or tools (e.g., Python, React)."
    )
    location: Optional[str] = Field(
        default=None, 
        description="Geographic locations or remote preferences."
    )
    seniority: Optional[str] = Field(
        default=None, 
        description="Experience levels like 'Senior', 'Junior', or 'Lead'."
    )

class RouteDecision(BaseModel):
    """Structured output for the Semantic Router."""
    route: Literal[
        "direct_search", 
        "cross_reference", 
        "summarize", 
        "general_chat", 
        "off_topic"
    ] = Field(
        description="The chosen cognitive pathway."
    )
    
    # We now use our dedicated EntityModel here
    entities: EntityModel = Field(
        default_factory=lambda: EntityModel(),
        description="Categorized entities extracted from the user query."
    )
    
    reasoning: str = Field(description="A brief explanation of why this route was chosen.")