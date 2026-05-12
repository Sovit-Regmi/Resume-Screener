from enum import Enum
import logging
from typing import Type, Any, Dict

# The infrastructure layer: Hiding LangChain from the rest of the app
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# Import the contract and the raw string prompts
from interfaces import ILLMService,TemplateKey


from prompts.chat_prompts import CHAT_SYSTEM_PROMPT, CHAT_HUMAN_PROMPT
from prompts.contextualization_prompts import CONDENSE_SYSTEM_PROMPT, CONDENSE_HUMAN_PROMPT
from prompts.router_prompts import ROUTER_SYSTEM_PROMPT
from prompts.synthesis_prompts import SYNTHESIS_SYSTEM_PROMPT, SYNTHESIS_HUMAN_PROMPT
from prompts.summary_prompts import SUMMARY_SYSTEM_PROMPT, SUMMARY_HUMAN_PROMPT
from prompts.off_topic_prompts import OFF_TOPIC_SYSTEM_PROMPT, OFF_TOPIC_HUMAN_PROMPT
from prompts.cross_reference_prompts import CROSS_REFERENCE_SYSTEM_PROMPT, CROSS_REFERENCE_HUMAN_PROMPT
from prompts.entity_extraction_prompts import ENTITY_EXTRACTION_HUMAN_PROMPT,ENTITY_EXTRACTION_SYSTEM_PROMPT


logger = logging.getLogger(__name__)


class GroqLLMService(ILLMService):
    """
    A concrete implementation of ILLMService that pre-compiles 
    templates at boot to maximize performance.
    """
    def __init__(self, config: Any):
        # 1. Initialize Dual-Model Architecture
        self._fast_llm = ChatGroq(
            api_key=config.groq_api_key, 
            model=config.router_model, 
            temperature=0
        )
        
        self._smart_llm = ChatGroq(
            api_key=config.groq_api_key, 
            model=config.synthesis_model, 
            temperature=config.synthesis_temperature
        )
        
        self._text_parser = StrOutputParser()

        # ---------------------------------------------------------
        # PRE-COMPILATION (Happens exactly once at startup)
        # ---------------------------------------------------------
        
        self._router_template = ChatPromptTemplate.from_messages([
            ("system", ROUTER_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{query}")
        ])

        self._cross_reference_template = ChatPromptTemplate.from_messages([
            ("system", CROSS_REFERENCE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),

            ("human", CROSS_REFERENCE_HUMAN_PROMPT)
        ])

        # =================================================
        # GENERAL CHAT TEMPLATE
        # =================================================

        self._chat_template = ChatPromptTemplate.from_messages([
            ("system", CHAT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),

            ("human", CHAT_HUMAN_PROMPT)
        ])

        # =================================================
        # CONDENSE TEMPLATE
        # =================================================

        self._condense_template = ChatPromptTemplate.from_messages([
            ("system", CONDENSE_SYSTEM_PROMPT),

            MessagesPlaceholder(variable_name="chat_history"),

            ("human", CONDENSE_HUMAN_PROMPT)
        ])

        # =================================================
        # SYNTHESIS TEMPLATE
        # =================================================

        self._synthesis_template = ChatPromptTemplate.from_messages([
            ("system", SYNTHESIS_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),

            ("human", SYNTHESIS_HUMAN_PROMPT)
        ])

        # =================================================
        # SUMMARY TEMPLATE
        # =================================================

        self._summary_template = ChatPromptTemplate.from_messages([
            ("system", SUMMARY_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),

            ("human", SUMMARY_HUMAN_PROMPT)
        ])

        # =================================================
        # OFF TOPIC TEMPLATE
        # =================================================

        self._off_topic_template = ChatPromptTemplate.from_messages([
            ("system", OFF_TOPIC_SYSTEM_PROMPT),
            ("human", OFF_TOPIC_HUMAN_PROMPT)
        ])

        self._identity_extract_template = ChatPromptTemplate.from_messages([
            ("system", ENTITY_EXTRACTION_SYSTEM_PROMPT),
            ("human", ENTITY_EXTRACTION_HUMAN_PROMPT)
        ])
  
        logger.info("GroqLLMService initialized: All templates pre-compiled.")
        self._parser = StrOutputParser()
        self._chains = {

            TemplateKey.CHAT:
                self._chat_template
                | self._fast_llm
                | self._parser,

            TemplateKey.CONDENSE:
                self._condense_template
                | self._fast_llm
                | self._parser,

            TemplateKey.SYNTHESIS:
                self._synthesis_template
                | self._smart_llm
                | self._parser,

            TemplateKey.SUMMARY:
                self._summary_template
                | self._smart_llm
                | self._parser,

            TemplateKey.OFF_TOPIC:
                self._off_topic_template
                | self._fast_llm
                | self._parser,
            
            TemplateKey.CROSS_REFERENCE:
                self._cross_reference_template
                | self._smart_llm
                | self._parser,

             
               
            
               
        }

    def get_structured_output(self, template_key: TemplateKey,variables: Dict[str, Any], response_schema: Type[Any]) -> Any:
        """
        Uses pre-compiled router template to return validated JSON/Pydantic objects.
        """
        try:
            
            structured_llm = self._fast_llm.with_structured_output(response_schema)
            if template_key == TemplateKey.ROUTE:
                chain = self._router_template | structured_llm
                
            elif template_key == TemplateKey.EXTRACT_IDENTITY:
                chain = self._identity_extract_template | structured_llm
               
            else:
                raise ValueError(f"TemplateKey {template_key} is not supported for structured output.")
            
            return chain.invoke(variables)
            

            return chain.invoke(variables)
        except Exception as e:
            logger.error(f"Structured Output Error: {e}")
            raise
            
   

    def get_text_output(self, template_key: TemplateKey, variables: Dict[str, Any]) -> str:
        """
        Selects a pre-compiled template by key and executes.
        """
        try:
            # Select Brain
            
            chain = self._chains.get(template_key)
            if not chain:
                raise ValueError(
                    f"Unknown template key: {template_key}"
                )

            return chain.invoke(variables)
            
            
        except Exception as e:
            logger.error(f"GroqLLMService Text Output Error for key '{template_key}': {e}")
            raise