import logging
import re
from app_config import AppContainer








logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
   

    # =============================
    # Application Logic
    # =============================
    
    # 4. The UI Loop (Terminal)
    print("\n" + "="*50)
    print("Welcome to the AI Engineering Assistant")
    print("="*50 + "\n")
    app = AppContainer().get_app()

    # ==========================================
    # PHASE 1: INGESTION (Runs exactly once)
    # ==========================================
    target_folder = "./Data"
    try:
        logger.info(f"Scanning directory: {target_folder}")
        receipt = app.pipeline.ingest_directory(target_folder, batch_size=100)
        logger.info(
            f"Ingestion Complete! [New: {receipt.newly_processed} | "
            f"Skipped: {receipt.skipped_duplicates} | Failed: {receipt.failed}]"
        )
    except Exception as e:
        logger.error(f"Failed to ingest documents: {e}")
        # We don't necessarily want to exit if ingestion fails, 
        # the user might still want to query existing DB data.
    print("\n" + "="*50)
    print("🤖 RAG System Ready! Type 'quit' to exit.")
    print("="*50)
    while True:
        try:
            # 1. Get User Input
            user_input = input("\nYou: ").strip()
            
            # 2. Check for Exit Command
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Shutting down safely. Goodbye!")
                break
                
            # Skip empty messages
            if not user_input:
                continue
                
            # 3. Hand off to the Orchestrator (The Brain!)
            # Note: I am assuming your RAGFascade has a method named `chat` or `execute`
            response = app.rag.process_query(user_input) 
            
            # 4. Print the AI's response
            print(f"\nAI: {response}")
            
        except KeyboardInterrupt:
            # Catches CTRL+C so it exits cleanly instead of throwing a massive error block
            print("\nForce quitting. Goodbye!")
            break
        except Exception as e:
            logger.error(f"An error occurred during chat: {e}")
            print("\nAI: Sorry, my circuits got crossed. Let's try that again.")
    

  


if __name__ == "__main__":
    main()