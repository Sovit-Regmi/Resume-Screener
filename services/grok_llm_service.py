import logging
from typing import Type, Any, Dict, List, Optional

# Infrastructure Layer
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# Contracts and Prompts
from interfaces import ILLMService, TemplateKey
from prompts.chat_prompts import CHAT_SYSTEM_PROMPT, CHAT_HUMAN_PROMPT
from prompts.contextualization_prompts import CONDENSE_SYSTEM_PROMPT, CONDENSE_HUMAN_PROMPT
from prompts.synthesis_prompts import SYNTHESIS_SYSTEM_PROMPT, SYNTHESIS_HUMAN_PROMPT
from prompts.summary_prompts import SUMMARY_SYSTEM_PROMPT, SUMMARY_HUMAN_PROMPT
from prompts.cross_reference_prompts import CROSS_REFERENCE_SYSTEM_PROMPT, CROSS_REFERENCE_HUMAN_PROMPT
from prompts.entity_extraction_prompts import ENTITY_EXTRACTION_SYSTEM_PROMPT, ENTITY_EXTRACTION_HUMAN_PROMPT

logger = logging.getLogger(__name__)

class GroqLLMService(ILLMService):
    """
    A concrete implementation of ILLMService that manages both 'Fast' and 'Smart' models.
    Handles Tool Calling for the Chatbot and Structured Extraction for Ingestion.
    """
    def __init__(self, config: Any):
        # 1. Initialize Dual-Model Architecture
        # Fast Model (e.g., Llama 3 8B) for simple tasks like condensing and extraction
        self._fast_llm = ChatGroq(
            api_key=config.groq_api_key, 
            model=config.router_model, 
            temperature=0
        )
        
        # Smart Model (e.g., Llama 3 70B) for complex reasoning and tool calling
        self._smart_llm = ChatGroq(
            api_key=config.groq_api_key, 
            model=config.synthesis_model, 
            temperature=config.synthesis_temperature
        )
        
        self._parser = StrOutputParser()

        # ---------------------------------------------------------
        # PRE-COMPILATION (Compiled once at startup for low latency)
        # ---------------------------------------------------------
        
        # Chat / General
        self._chat_template = ChatPromptTemplate.from_messages([
            ("system", CHAT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", CHAT_HUMAN_PROMPT)
        ])

        # Query Transformation (Standalone Query)
        self._condense_template = ChatPromptTemplate.from_messages([
            ("system", CONDENSE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", CONDENSE_HUMAN_PROMPT)
        ])

        # Synthesis (General RAG answers)
        self._synthesis_template = ChatPromptTemplate.from_messages([
            ("system", SYNTHESIS_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", SYNTHESIS_HUMAN_PROMPT)
        ])

        # Summary (High-K broad overviews)
        self._summary_template = ChatPromptTemplate.from_messages([
            ("system", SUMMARY_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", SUMMARY_HUMAN_PROMPT)
        ])

        # Comparison (Multi-candidate analysis)
        self._cross_reference_template = ChatPromptTemplate.from_messages([
            ("system", CROSS_REFERENCE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", CROSS_REFERENCE_HUMAN_PROMPT)
        ])

       

        # Identity Extraction (Used for Ingestion)
        self._identity_extract_template = ChatPromptTemplate.from_messages([
            ("system", ENTITY_EXTRACTION_SYSTEM_PROMPT),
            ("human", ENTITY_EXTRACTION_HUMAN_PROMPT)
        ])

        # ---------------------------------------------------------
        # CHAIN REGISTRY
        # ---------------------------------------------------------
        self._chains = {
            TemplateKey.CHAT: self._chat_template | self._fast_llm | self._parser,
            TemplateKey.CONDENSE: self._condense_template | self._fast_llm | self._parser,
            TemplateKey.SYNTHESIS: self._synthesis_template | self._smart_llm | self._parser,
            TemplateKey.SUMMARY: self._summary_template | self._smart_llm | self._parser,
            TemplateKey.CROSS_REFERENCE: self._cross_reference_template | self._smart_llm | self._parser,
        }

        logger.info("GroqLLMService initialized: All chains and templates ready.")

    def get_agent_llm(self, tools: List[Any]) -> Any:
        """
        Binds a list of tools to the Smart LLM to enable Agentic tool calling.
        """
        try:
            logger.info(f"Binding {len(tools)} tools to the Agent LLM.")
            # temperature=0 is standard for tool selection to ensure deterministic results
            return self._smart_llm.bind_tools(tools)
        except Exception as e:
            logger.error(f"Error binding tools to LLM: {e}")
            raise

    def get_structured_output(self, template_key: TemplateKey, variables: Dict[str, Any], response_schema: Type[Any]) -> Any:
        """
        Executes a chain that returns a Pydantic object.
        Primarily used for the Identity Extraction during Ingestion.
        """
        try:
            # .with_structured_output is the standard way to enforce Pydantic/JSON schemas
            structured_llm = self._fast_llm.with_structured_output(response_schema)
            
            if template_key == TemplateKey.EXTRACT_IDENTITY:
                chain = self._identity_extract_template | structured_llm
                return chain.invoke(variables)
            
            raise ValueError(f"TemplateKey {template_key} is not configured for structured output.")
        except Exception as e:
            logger.error(f"GroqLLMService Structured Output Error: {e}")
            raise

    def get_text_output(self, template_key: TemplateKey, variables: Dict[str, Any]) -> str:
        """
        Executes a pre-compiled text-to-text chain based on the provided TemplateKey.
        """
        try:
            chain = self._chains.get(template_key)
            if not chain:
                raise ValueError(f"Unknown template key: {template_key}")

            return chain.invoke(variables)
        except Exception as e:
            logger.error(f"GroqLLMService Text Output Error for key '{template_key}': {e}")
            raise