import logging
from typing import List, Optional
from interfaces import ILLMService
from route_decision import RouteDecision
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class CrossReferenceStrategy:
    """
    DESK 3b: THE COMPARATOR
    Handles comparing multiple candidates by locking the search to specific names
    while allowing the Vector DB to semantically relate skills.
    Includes a verification layer to ensure data belongs to the correct candidates.
    """
    def __init__(self, retriever, llm_service: ILLMService):
        self.retriever = retriever
        self.llm_service = llm_service

    def execute(self, standalone_query: str, chat_history: List, decision: RouteDecision) -> str:
        logger.info("CrossReferenceStrategy: Executing comparative analysis.")

        try:
            search_kwargs = {}
            candidate_names = []
            
            # 1. THE HARD DOOR (Names)
            # Normalize names to ensure the filter matches your metadata format
            if decision.entities.candidate_name:
                candidate_names = [n.strip().title() for n in decision.entities.candidate_name]
                search_kwargs["filter"] = {"candidate_name": {"$in": candidate_names}}
                logger.info(f"🔒 Multi-Name Filter: {candidate_names}")
            
            # 2. THE SOFT WINDOW (Skills)
            # We append skills to the query text instead of filtering.
            # This allows the Vector DB to find related concepts (e.g., 'Django' for 'Python').
            search_text = standalone_query
            if decision.entities.skills:
                search_text += f" focus on: {', '.join(decision.entities.skills)}"

            # 3. RETRIEVE
            docs = self.retriever.invoke(
                search_text, 
                config={"configurable": {"search_kwargs": search_kwargs}}
            )

            # ---------------------------------------------------------
            # 4. THE VERIFICATION GATE (The Bouncer)
            # Ensures no 'stray' candidates leak into the comparison context.
            # ---------------------------------------------------------
            valid_docs = []
            if candidate_names:
                lower_requested_names = [n.lower() for n in candidate_names]
                
                for d in docs:
                    doc_name = str(d.metadata.get("candidate_name", "")).strip().lower()
                    if any(req_name in doc_name for req_name in lower_requested_names):
                        valid_docs.append(d)
                
                if not valid_docs:
                    name_str = " or ".join(candidate_names)
                    logger.warning(f"Comparison Gate: No valid data found for {name_str}.")
                    return f"I tried to compare those candidates, but I couldn't find relevant resume data for {name_str}."
            else:
                valid_docs = docs
            # ---------------------------------------------------------

            # 5. DEDUPLICATE
            unique_texts = []
            seen = set()
            for doc in valid_docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen:
                    unique_texts.append(doc.page_content)
                    seen.add(content_hash)

            if not unique_texts:
                return "I found the candidates, but no specific information matches your comparison criteria."

            context = "\n\n---\n\n".join(unique_texts)

            # 6. SYNTHESIZE
            # The CROSS_REFERENCE template should be optimized to highlight differences/similarities.
            return self.llm_service.get_text_output(
                template_key=TemplateKey.CROSS_REFERENCE,
                variables={
                    "context": context,
                    "question": standalone_query,
                    "chat_history": chat_history
                }
            )
            
        except Exception as e:
            logger.error(f"Cross Reference Strategy failed: {e}")
            return "An error occurred while comparing the candidate profiles."