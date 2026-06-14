import sys
import os
from src.agent.scraper import scrape_islamweb_sync

def save_fatwas_to_txt(fatwas, filename="scraped_results.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Scraped {len(fatwas)} fatwas\n")
        f.write("="*50 + "\n\n")
        
        for i, fatwa in enumerate(fatwas, 1):
            f.write(f"Fatwa #{i}\n")
            f.write(f"Title: {fatwa.get('title')}\n")
            f.write(f"URL: {fatwa.get('fatwa_url')}\n")
            f.write(f"Date: {fatwa.get('date')}\n")
            f.write(f"Categories: {' > '.join(fatwa.get('categories', []))}\n")
            f.write("-" * 20 + "\n")
            f.write(f"Question:\n{fatwa.get('question')}\n\n")
            f.write("-" * 20 + "\n")
            f.write(f"Answer:\n{fatwa.get('answer')}\n")
            f.write("\n" + "="*50 + "\n\n")
    
    print(f"Results saved to {filename}")

if __name__ == "__main__":
    # Ensure stdout handles UTF-8 for Arabic characters
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        
    query = "حكم طواف الحج"
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    
    print(f"Testing scraper with query: '{query}'...")
    try:
        results = scrape_islamweb_sync(query, max_fatwas=3)
        if results:
            save_fatwas_to_txt(results)
        else:
            print("No results found.")
    except Exception as e:
        print(f"An error occurred: {e}")
