from pydantic import BaseModel, Field
from typing import Literal, Optional, List

class EntityModel(BaseModel):
    candidate_name: List[str] = Field(
        default_factory=list, 
        description="List of candidate names. NEVER null. Use [] if none."
    )
    skills: List[str] = Field(
        default_factory=list, 
        description="List of technical skills. NEVER null. Use [] if none."
    )
    # CHANGE THESE TO LISTS TO PREVENT THE 400 CRASH
    location: List[str] = Field(
        default_factory=list,
        description="List of locations. NEVER null. Use [] if none."
    )
    seniority: List[str] = Field(
        default_factory=list,
        description="List of seniority levels (e.g., Senior, Junior). NEVER null. Use [] if none."
    )
class RouteDecision(BaseModel):
    """Structured output for the Semantic Router (Desk 1)."""
    route: Literal[
        "direct_search",    # Searching for one specific person
        "cross_reference",  # Comparing 2+ people or relative traits
        "job_match",        # The 'Judge'/Map-Reduce logic for JDs
        "summarize",        # Quick profile overview
        "general_chat",     # HR/System questions
        "off_topic"         # Non-recruitment queries
    ] = Field(
        description="The chosen cognitive pathway."
    )
    
    entities: EntityModel = Field(
        default_factory=lambda: EntityModel(),
        description="Categorized entities extracted from the user query."
    )
    
    reasoning: str = Field(
        description="A brief explanation of why this route was chosen and how it resolved context (like 'him' to a name)."
    )