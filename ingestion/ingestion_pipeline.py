import os
import json
import hashlib
import logging
from abc import ABC, abstractmethod
from typing import List, Dict
from pydantic import BaseModel, Field

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# Interfaces
from interfaces import ILLMService, TemplateKey

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==========================================
# 1. SCHEMAS (The Data Contracts)
# ==========================================

class CandidateIdentity(BaseModel):
    """The soft metadata extracted by the LLM from the header."""
    candidate_name: str = Field(description="The full name of the candidate. Return 'Unknown' if not found.")

class IngestionSummary(BaseModel):
    """The final report after a directory run."""
    total_found: int
    newly_processed: int
    skipped_duplicates: int
    failed: int
    processed_files: List[str]

# ==========================================
# 2. INTERFACES
# ==========================================

class IDocumentIngestor(ABC):
    @abstractmethod
    def ingest_directory(self, folder_path: str, batch_size: int = 100) -> IngestionSummary:
        pass

# ==========================================
# 3. ENTERPRISE IMPLEMENTATION
# ==========================================

class CandidateIngestionPipeline(IDocumentIngestor):
    def __init__(
        self, 
        parent_retriever, 
        bm25_retriever, 
        llm_service: ILLMService,  # <--- Dependency Injected via Interface
        ledger_path: str = "data/ingestion_ledger.json"
    ):
        self.parent_retriever = parent_retriever
        self.bm25_retriever = bm25_retriever
        self.llm_service = llm_service
        self.ledger_path = ledger_path
        self.ledger = self._load_ledger()

    # --- STATE MANAGEMENT (Duplicate Prevention) ---

    def _load_ledger(self) -> Dict[str, str]:
        if os.path.exists(self.ledger_path):
            with open(self.ledger_path, 'r') as f:
                return json.load(f)
        return {}

    def _save_ledger(self) -> None:
        os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)
        with open(self.ledger_path, 'w') as f:
            json.dump(self.ledger, f, indent=4)

    def _get_file_hash(self, file_path: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    # --- OPTIMIZED ENRICHMENT ---

    def _extract_name_via_llm(self, text_snippet: str) -> str:
        """Uses the centralized ILLMService to cleanly extract the candidate's name."""
        try:
            # We pass the snippet as user_input. The ILLMService handles the prompting.
            result = self.llm_service.get_structured_output(
                template_key=TemplateKey.EXTRACT_IDENTITY,
                variables={"pdf_content": text_snippet},
                response_schema=CandidateIdentity
            )
            extracted_name = result.candidate_name.strip().title()
            return extracted_name
        except Exception as e:
            logger.error(f"LLM Name Extraction failed via Service: {e}")
            return "Unknown Candidate"

    # --- PIPELINE EXECUTION ---

    def _process_single_pdf(self, file_path: str, clean_filename: str) -> List[Document]:
        """Loads, chunks, and tags a single PDF. Returns the chunks, does NOT insert."""
        try:
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            
            if not pages:
                logger.error(f"Failed to load or empty PDF: {clean_filename}")
                return []

            # 1. Extract Name (First 1000 chars)
            logger.info(f"Extracting identity for: {clean_filename}")
            header_text = pages[0].page_content[:1000]
            candidate_name = self._extract_name_via_llm(header_text)

            print(f"extracted name is {candidate_name}")
            
            # 2. Fallback
            if candidate_name.lower() in ["unknown", "unknown candidate", ""]:
                candidate_name = clean_filename.replace('.pdf', '').replace('_', ' ').title()

            # 3. Merge Metadata
            final_metadata = {
                "source_filename": clean_filename,
                "candidate_name": candidate_name
            }
            
            # 4. Tag every chunk
            for page in pages:
                page.metadata.update(final_metadata)

            return pages

        except Exception as e:
            logger.error(f"Error processing {clean_filename}: {e}")
            return []

    def ingest_directory(self, folder_path: str, batch_size: int = 100) -> IngestionSummary:
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Directory not found: {folder_path}")

        pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
        
        summary = IngestionSummary(
            total_found=len(pdf_files), newly_processed=0,
            skipped_duplicates=0, failed=0, processed_files=[]
        )

        logger.info(f"Starting pipeline. Found {summary.total_found} PDFs.")

        documents_to_insert = []
        ledger_updates_this_batch = {}

        for filename in pdf_files:
            file_path = os.path.join(folder_path, filename)
            file_hash = self._get_file_hash(file_path)

            if filename in self.ledger and self.ledger[filename] == file_hash:
                summary.skipped_duplicates += 1
                continue

            pages = self._process_single_pdf(file_path, filename)
            
            if pages:
                documents_to_insert.extend(pages)
                ledger_updates_this_batch[filename] = file_hash
                summary.newly_processed += 1
                summary.processed_files.append(filename)
            else:
                summary.failed += 1

            if len(documents_to_insert) >= batch_size:
                self._flush_batch_to_db(documents_to_insert, ledger_updates_this_batch)
                documents_to_insert = []
                ledger_updates_this_batch = {}

        if documents_to_insert:
            self._flush_batch_to_db(documents_to_insert, ledger_updates_this_batch)

        if summary.newly_processed > 0:
            self._update_keyword_index()
            logger.info("Pipeline complete. Search indices synced.")

        return summary

    def _flush_batch_to_db(self, documents: List[Document], new_ledger_entries: dict):
        logger.info(f"Flushing batch of {len(documents)} document chunks to Vector Database...")
        try:
            self.parent_retriever.add_documents(documents)
            self.ledger.update(new_ledger_entries)
            self._save_ledger()
        except Exception as e:
            logger.error(f"Batch database insertion failed! Error: {e}")

    def _update_keyword_index(self) -> None:
        """Rebuilds the BM25 Keyword index from the underlying DocStore."""
        logger.info("Rebuilding BM25 Keyword Index...")
        try:
            # 1. Ask LangChain for all the keys currently in the store
            all_keys = list(self.parent_retriever.docstore.yield_keys())
            
            if not all_keys:
                logger.info("No documents found in DocStore. Skipping BM25 sync.")
                return

            # 2. Use mget() to fetch the actual documents using those keys
            all_parent_docs = self.parent_retriever.docstore.mget(all_keys)
            
            # 3. Filter out any empty results just to be safe
            valid_docs = [doc for doc in all_parent_docs if doc is not None]

            if valid_docs:
                self.bm25_retriever.add_texts([doc.page_content for doc in valid_docs])
                logger.info(f"BM25 synced with {len(valid_docs)} total parent documents.")
                
        except Exception as e:
            logger.error(f"Failed to update BM25 index: {e}")