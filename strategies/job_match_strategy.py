import logging
from typing import List, Dict, Any, Optional
from interfaces import ILLMService
from services.grok_llm_service import TemplateKey

logger = logging.getLogger(__name__)

class JobMatchStrategy:
    """
    DESK 4: THE JUDGE (Map-Reduce)
    
    Scores candidates individually against a Job Description (Map) 
    and then synthesizes a final ranking (Reduce). 
    Includes strict metadata verification to prevent hallucinating 'Ghost' candidates.
    """
    def __init__(self, retriever: Any, llm_service: ILLMService):
        self.retriever = retriever
        self.llm_service = llm_service

    def execute(
        self, 
        query: str, 
        candidate_names: Optional[List[str]] = None, 
        chat_history: Optional[List] = None
    ) -> str:
        """
        Executes the Map-Reduce matching logic using direct arguments.
        """
        logger.info("JobMatchStrategy: Initiating verified Map-Reduce reasoning.")
        
        # Ensure safe defaults for optional arguments
        names = candidate_names or []
        history = chat_history or []

        try:
            # 1. THE MAP PHASE: Create Individual Evaluations
            # We fetch data and bundle it by candidate identity.
            candidate_data = (
                self._retrieve_specific_candidates(names, query)
                if names else 
                self._retrieve_global_candidates(query)
            )

            if not candidate_data:
                logger.warning("JobMatchStrategy: No valid candidate data retrieved.")
                return "I couldn't find any candidate profiles in the database that match the criteria for this job description."

            scorecards = []
            for name, context in candidate_data.items():
                logger.info(f"Mapping: Generating scorecard for {name}...")
                
                # Each candidate is evaluated in total isolation (Empty chat_history)
                # to prevent cross-candidate bias or data leakage.
                evaluation = self.llm_service.get_text_output(
                    template_key=TemplateKey.SUMMARY,
                    variables={
                        "context": context,
                        "question": f"Act as an expert recruiter. Evaluate this candidate's fit for: {query}",
                        "chat_history": []  
                    }
                )
                scorecards.append(f"### Candidate: {name}\n{evaluation}")

            # 2. THE REDUCE PHASE: Final Comparison & Ranking
            logger.info(f"Reducing: Ranking {len(scorecards)} verified candidates.")
            
            all_evaluations_context = "\n\n---\n\n".join(scorecards)
            
            final_recommendation = self.llm_service.get_text_output(
                template_key=TemplateKey.SYNTHESIS,
                variables={
                    "context": all_evaluations_context,
                    "question": f"Based on these evaluations, who is the best fit for: {query}?",
                    "chat_history": history
                }
            )

            return final_recommendation

        except Exception as e:
            logger.error(f"Job Match Strategy failed: {e}")
            return "I encountered an error while matching candidates to the job description."

    def _retrieve_specific_candidates(self, names: List[str], query: str) -> Dict[str, str]:
        """Locks search to specific names and verifies metadata identity."""
        bundles = {}
        normalized_requested_names = [n.strip().title() for n in names]
        
        for name in normalized_requested_names:
            docs = self.retriever.invoke(
                query, 
                config={"configurable": {"search_kwargs": {"filter": {"candidate_name": name}}}}
            )
            
            # THE VERIFICATION GATE: Ensure only chunks for the specific target are used
            valid_content = []
            for d in docs:
                doc_name = str(d.metadata.get("candidate_name", "")).strip().title()
                if name in doc_name:
                    valid_content.append(d.page_content)
            
            if valid_content:
                bundles[name] = "\n".join(valid_content)
                
        return bundles

    def _retrieve_global_candidates(self, query: str) -> Dict[str, str]:
        """Performs a global search and strictly groups results by valid metadata names."""
        docs = self.retriever.invoke(query)
        bundles = {}
        
        for d in docs:
            # GHOST BLOCKING: Ignore chunks with missing or 'Unknown' names
            name = d.metadata.get("candidate_name")
            if name and str(name).strip().lower() not in ["unknown", "none", "null"]:
                clean_name = str(name).strip().title()
                bundles[clean_name] = bundles.get(clean_name, "") + "\n" + d.page_content
                
        return bundles