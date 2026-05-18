import logging
import argparse
import sys
from app_config import AppContainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    # 1. Parse Command Line Arguments
    parser = argparse.ArgumentParser(description="Start the Recruitment RAG Assistant.")
    parser.add_argument(
        '--ingest', 
        action='store_true', 
        help="Run the ingestion pipeline on the ./Data folder before starting chat."
    )
    args = parser.parse_args()

    print("\n" + "="*50)
    print("🚀 Booting up the Agentic Recruitment Assistant...")
    print("="*50 + "\n")
    
    # 2. Boot the Application
    try:
        app = AppContainer().get_app()
    except Exception as e:
        logger.critical(f"Failed to boot application: {e}")
        sys.exit(1)

    # 3. Optional Ingestion Phase (Runs only if --ingest flag is passed)
    if args.ingest:
        print("\n[Running Ingestion Pipeline...]")
        target_folder = "./Data"
        try:
            logger.info(f"Scanning directory: {target_folder}")
            receipt = app.pipeline.ingest_directory(target_folder, batch_size=100)
            logger.info(
                f"Ingestion Complete! [New: {receipt.newly_processed} | "
                f"Skipped: {receipt.skipped_duplicates} | Failed: {receipt.failed}]"
            )
            print("✅ Ingestion Phase Complete.")
        except Exception as e:
            logger.error(f"Failed to ingest documents: {e}")
            print("⚠️ Ingestion failed, but starting chat anyway...")

    # 4. The UI Loop (Terminal)
    print("\n" + "="*50)
    print("🤖 Agentic RAG System Ready! Type 'quit' to exit.")
    print("="*50)
    
    while True:
        try:
            # A. Get User Input
            user_input = input("\nYou: ").strip()
            
            # B. Check for Exit Command
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nShutting down safely. Goodbye!")
                break
                
            if not user_input:
                continue
                
            # C. UX Upgrade: Let the user know the multi-step agent is working
            print("AI is thinking (Transforming -> Routing -> Retrieving)...", end="\r")
                
            # D. Hand off to the Orchestrator
            response = app.rag.process_query(user_input) 
            
            # E. Print the AI's response (Overwrites the "thinking" message)
            # The ANSI escape code \033[K clears the line so the "thinking" text disappears
            print(f"\033[K\nAI: {response}")
            
        except KeyboardInterrupt:
            # Catches CTRL+C so it exits cleanly
            print("\nForce quitting. Goodbye!")
            break
        except Exception as e:
            logger.error(f"An error occurred during chat: {e}")
            print("\033[K\nAI: Sorry, my circuits got crossed. Let's try that again.")

if __name__ == "__main__":
    # To run WITH ingestion: python main.py --ingest
    # To run ONLY chat:      python main.py
    main()