import logging
from typing import List, Optional
from interfaces import ILLMService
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

    def execute(
        self, 
        standalone_query: str, 
        candidate_names: List[str], 
        skills: Optional[List[str]] = None, 
        chat_history: Optional[List] = None
    ) -> str:
        """
        Executes a comparative search across multiple specific candidates.
        """
        logger.info(f"CrossReferenceStrategy: Comparing {candidate_names}")

        history = chat_history or []
        requested_skills = skills or []

        try:
            search_kwargs = {}
            normalized_names = []
            
            # 1. THE HARD DOOR (Metadata Filtering)
            if candidate_names:
                normalized_names = [n.strip().title() for n in candidate_names]
                # Filter strictly to the candidates the LLM identified
                search_kwargs["filter"] = {"candidate_name": {"$in": normalized_names}}
                logger.info(f"🔒 Multi-Name Filter Applied: {normalized_names}")
            
            # 2. THE SOFT WINDOW (Query Refinement)
            # We use semantic search for skills to find synonyms/related tech.
            search_text = standalone_query
            if requested_skills:
                search_text += f" focus on: {', '.join(requested_skills)}"
            else:
                # If no skills mentioned, provide a semantic hint for the Vector DB
                # to fetch high-value sections like Experience and Technical Skills.
                search_text = f"Comprehensive professional summary, work experience, and core competencies of {', '.join(normalized_names)}"

            # 3. RETRIEVE
            docs = self.retriever.invoke(
                search_text, 
                config={"configurable": {"search_kwargs": search_kwargs}}
            )

            # ---------------------------------------------------------
            # 4. THE VERIFICATION GATE (The Bouncer)
            # Ensures chunks for 'Candidate A' don't get used for 'Candidate B'
            # ---------------------------------------------------------
            valid_docs = []
            if normalized_names:
                lower_requested_names = [n.lower() for n in normalized_names]
                
                for d in docs:
                    doc_name = str(d.metadata.get("candidate_name", "")).strip().lower()
                    if any(req_name in doc_name for req_name in lower_requested_names):
                        valid_docs.append(d)
                
                if not valid_docs:
                    name_str = " and ".join(normalized_names)
                    logger.warning(f"Comparison Gate: No valid data found for {name_str}.")
                    return f"I searched for {name_str}, but I couldn't find enough resume data to make a side-by-side comparison."
            else:
                valid_docs = docs
            # ---------------------------------------------------------

            # 5. DEDUPLICATE (Ensure no redundant text enters the synthesis context)
            unique_texts = []
            seen = set()
            for doc in valid_docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen:
                    unique_texts.append(doc.page_content)
                    seen.add(content_hash)

            if not unique_texts:
                return "I found the candidates, but their resumes don't contain specific information regarding those criteria."

            context = "\n\n---\n\n".join(unique_texts)

            # 6. SYNTHESIZE
            # Uses the dedicated CROSS_REFERENCE template to format a comparative response
            return self.llm_service.get_text_output(
                template_key=TemplateKey.CROSS_REFERENCE,
                variables={
                    "context": context,
                    "question": standalone_query,
                    "chat_history": history
                }
            )
            
        except Exception as e:
            logger.error(f"Cross Reference Strategy failed: {e}")
            return "I encountered an error while trying to compare those candidate profiles."