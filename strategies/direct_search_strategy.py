import logging
from typing import List, Optional
from interfaces import ILLMService
from route_decision import RouteDecision
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class DirectSearchStrategy:
    """
    DESK 3a: THE WORKER (Direct Search)
    Executes a standard RAG pipeline designed for querying a SINGLE candidate.
    Includes a strict Verification Gate to prevent identity hallucinations.
    """
    def __init__(self, retriever, llm_service: ILLMService):
        self.retriever = retriever
        self.llm_service = llm_service

    def execute(self, standalone_query: str, chat_history: List, decision: Optional[RouteDecision]) -> str:
        logger.info(f"DirectSearchStrategy executing for: '{standalone_query}'")

        try:
            search_kwargs = {}
            candidate_names = []
            
            # 1. METADATA FILTER SETUP (The Guest List)
            # Refactored to handle the List[str] from our EntityModel
            if decision and decision.entities and decision.entities.candidate_name:
                candidate_names = [n.strip().title() for n in decision.entities.candidate_name]
                # Use $in operator to support one or multiple names safely
                search_kwargs["filter"] = {"candidate_name": {"$in": candidate_names}}
                logger.info(f"🔒 Name Filter Applied: {candidate_names}")

            # 2. QUERY REFINEMENT (The Soft Window)
            # Append extracted skills to guide the semantic/keyword search
            refined_query = standalone_query
            if decision and decision.entities and decision.entities.skills:
                skills_str = ", ".join(decision.entities.skills)
                refined_query += f" focus on: {skills_str}"

            # 3. RETRIEVE
            docs = self.retriever.invoke(
                refined_query, 
                config={"configurable": {"search_kwargs": search_kwargs}}
            )
            
 

            # ---------------------------------------------------------
            # 4. THE VERIFICATION GATE (The Bouncer)
            # CRITICAL: Even if the DB filtered it, we manually verify the chunks.
            # This prevents Keyword Retrievers from leaking other candidates' data.
            # ---------------------------------------------------------
            valid_docs = []
            if candidate_names:
                lower_requested_names = [n.lower() for n in candidate_names]
                
                for d in docs:
                    # Safely extract the candidate name from the chunk's metadata
                    doc_name = str(d.metadata.get("candidate_name", "")).strip().lower()
                    
                    # If this chunk belongs to ANY of the requested names, keep it
                    if any(req_name in doc_name for req_name in lower_requested_names):
                        valid_docs.append(d)
                
                # If the DB returned docs, but none of them belong to the requested person:
                if not valid_docs:
                    name_str = ", ".join(candidate_names)
                    logger.warning(f"Verification Gate Closed: No valid chunks found matching '{name_str}'.")
                    return f"I searched the database for {name_str}, but I could not find a corresponding resume or profile."
            else:
                # If no names were requested (global search), all docs are valid
                valid_docs = docs
            # ---------------------------------------------------------

            # 5. DEDUPLICATE (Apply only to verified documents)
            unique_texts = []
            seen_content = set()
            for doc in valid_docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    unique_texts.append(doc.page_content)
                    seen_content.add(content_hash)

            if not unique_texts:
                return "I couldn't find any specific information in the documents to answer that query."

            context_text = "\n\n---\n\n".join(unique_texts)

            # 6. SYNTHESIS
            logger.info(f"Synthesizing {len(unique_texts)} verified chunks.")
            return self.llm_service.get_text_output(
                template_key=TemplateKey.SYNTHESIS,
                variables={
                    "context": context_text,
                    "question": standalone_query,
                    "chat_history": chat_history
                },
            )
            
        except Exception as e:
            logger.error(f"Direct Search failed: {e}")
            return "An error occurred during retrieval and synthesis."