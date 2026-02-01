import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

def crawl_website(url: str) -> list[Document]:
    """
    Crawls a single website and extracts text content.
    Returns a list of Documents (usually one per page, or split).
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
            
        # Get text
        text = soup.get_text(separator=' ', strip=True)
        
        # Basic cleaning
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # Create metadata
        metadata = {
            "source": url,
            "title": soup.title.string if soup.title else url
        }
        
        return [Document(page_content=text, metadata=metadata)]
        
    except Exception as e:
        print(f"Error crawling {url}: {e}")
        return []

def crawl_websites(urls: list[str]) -> list[Document]:
    """
    Crawls a list of URLs.
    """
    all_docs = []
    for url in urls:
        if url.strip():
            docs = crawl_website(url.strip())
            all_docs.extend(docs)
    return all_docs
