import http.client
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

import requests
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.text_splitter import RecursiveCharacterTextSplitter

from log import Logger
from hybrid_searcher import HybridRetriever, BGERetriever, BM25Retriever

# Load configuration
CONFIG_PATH = "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Initialize logger
logger = Logger(__file__).create_logger()

# Initialize retrievers
bge_model_path = config.get('bge_model_path', 'BAAI/bge-large-zh-v1.5')
bge_retriever = BGERetriever(model_path=bge_model_path)
bm25_retriever = BM25Retriever()
hybrid_retriever = HybridRetriever(
    bge_retriever=bge_retriever, 
    bm25_retriever=bm25_retriever
)

def search_single_query(
    query: str, 
    limit: int = 10, 
    max_retries: int = 3, 
    retry_sleep: float = 1.0
) -> Dict[str, Any]:
    """
    Execute a single query search with retry mechanism.
    
    Args:
        query: Search query string
        limit: Maximum number of results to return
        max_retries: Maximum number of retry attempts
        retry_sleep: Sleep duration between retries (seconds)
        
    Returns:
        Dictionary containing query and search results with the following structure:
        {
            "query": str,
            "contents": List[str],  # List of markdown-formatted web page contents
            "error": Optional[str]  # Error message if any
        }
    """
    logger.info(f"Starting search: {query}, limit: {limit}")
    
    for attempt in range(max_retries):
        try:
            # Execute search
            conn = http.client.HTTPSConnection("google.serper.dev")
            payload = json.dumps({"q": query, "num": limit})
            headers = {
                'X-API-KEY': open(config['serper_api_key_path'], "r").read().strip(),
                'Content-Type': 'application/json'
            }
            
            conn.request("POST", "/search", payload, headers)
            res = conn.getresponse()
            data = res.read()
            search_results = json.loads(data)
            logger.debug(f"Search response status: {res.status}")
            
            # Extract URLs and fetch web page content
            organic_results = search_results.get("organic", [])
            if not organic_results:
                logger.warning(f"No search results found: {query}")
                return {"query": query, "contents": [], "error": f"No search results found for '{query}'"}

            
            contents = []
            for idx, result in enumerate(organic_results, 1):
                url = result.get("link", "")
                title = result.get("title", "No Title")
                
                if not url:
                    continue
                    
                logger.info(f"Fetching URL {idx}: {url}")
                
                for attempt_url in range(max_retries):
                    try:
                        # Fetch web page content
                        resp = requests.get(
                            f"https://r.jina.ai/{url}", 
                            headers=config.get('request_header', {}), 
                            timeout=10
                        )
                        if resp.status_code == 200:
                            contents.append(f"## [{title}]({url})\n\n{resp.text}")
                            logger.debug(f"Successfully fetched and converted URL {idx}")
                            break
                        else:
                            logger.warning(f"Cannot access URL {idx}: {url}, status: {resp.status_code}")
                    except Exception as e:
                        logger.warning(f"Error accessing URL {idx}: {url}, error: {str(e)}")
                        if attempt_url < max_retries - 1:
                            time.sleep(retry_sleep)
                        else:
                            logger.error(f"Failed to access URL {idx} after multiple attempts: {url}")
            
            if not contents:
                return {"query": query, "contents": [], "error": "Cannot access web page contents"}
            
            return {"query": query, "contents": contents, "error": None}
            
        except Exception as e:
            logger.warning(f"Search failed (attempt {attempt + 1}/{max_retries}): {query}, error: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(retry_sleep)
            else:
                return {"query": query, "contents": [], "error": f"Search failed: {str(e)}"}


def batch_search(
    queries: List[str], 
    limit: int = 10, 
    batch_size: int = 32, 
    max_retries: int = 3, 
    retry_sleep: float = 1.0, 
    chunk_size: int = 1000, 
    overlap: int = 200, 
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Perform batch search with parallel processing and hybrid retrieval.
    
    This function:
    1. Executes web searches for multiple queries in parallel batches
    2. Converts web pages to markdown format
    3. Splits documents into chunks with overlap
    4. Uses HybridRetriever to rank and return top-k most relevant chunks
    
    Args:
        queries: List of search query strings
        limit: Maximum number of search results per query
        batch_size: Number of queries to process in parallel
        max_retries: Maximum retry attempts per query
        retry_sleep: Sleep duration between retries (seconds)
        chunk_size: Size of text chunks for splitting
        overlap: Overlap size between consecutive chunks
        top_k: Number of top relevant chunks to return per query
        
    Returns:
        List of search results, each containing the most relevant text chunks
    """
    logger.info(f"Starting batch search: {len(queries)} queries, batch size: {batch_size}")
    
    all_results = []
    
    # Process in batches
    for i in range(0, len(queries), batch_size):
        batch_queries = queries[i:i + batch_size]
        
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = {
                executor.submit(search_single_query, query, limit, max_retries, retry_sleep): i
                for i, query in enumerate(batch_queries)
            }
            
            batch_search_results = [None] * len(batch_queries)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    result = future.result()
                    batch_search_results[idx] = result
                except Exception as e:
                    batch_search_results[idx] = {"query": query, "contents": [], "error": str(e)}

    # Prepare text chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )
    
    # Prepare data for batch retrieval
    queries_for_retrieval = []
    docs_list_for_retrieval = []
    
    for result in batch_search_results:
        query = result["query"]
        contents = result.get("contents", [])
        
        if not contents:
            all_results.append(result)
            continue
        
        # Split all page markdown content into chunks
        all_chunks = [doc.page_content for doc in text_splitter.create_documents(contents)]
        
        logger.info(f"Query '{query}' generated {len(all_chunks)} text chunks")
        
        queries_for_retrieval.append(query)
        docs_list_for_retrieval.append(all_chunks)

    batch_retrieved_chunks = hybrid_retriever.batch_retrieve(
        queries=queries_for_retrieval,
        docs_list=docs_list_for_retrieval,
        top_k=top_k
    )
    logger.info(f"Batch retrieval completed, processed {len(queries_for_retrieval)} queries")

    return batch_retrieved_chunks


# Initialize FastAPI application
app = FastAPI(
    title="WebRAG Retriever Service",
    description="A hybrid retrieval system combining web search with advanced document ranking",
    version="1.0.0"
)


class SearchRequest(BaseModel):
    """Search request model with validation."""
    queries: List[str]
    limit: int = 10
    batch_size: int = 32
    max_retries: int = 3
    retry_sleep: float = 1.0
    chunk_size: int = 1000
    overlap: int = 200
    top_k: int = 3


@app.get("/health")
def health_check():
    """
    Health check endpoint.
    
    Returns:
        Dictionary with service status
    """
    return {"status": "ok", "service": "WebRAG Retriever"}

@app.post("/search")
def search(request: SearchRequest):
    """
    Batch search with hybrid retrieval to filter most relevant text chunks.
    
    Args:
        request: Search request object containing:
            - queries: List of query strings
            - limit: Maximum results per query
            - batch_size: Number of queries to process in parallel
            - max_retries: Maximum retry attempts per query
            - retry_sleep: Sleep duration between retries (seconds)
            - chunk_size: Text chunk size for splitting
            - overlap: Overlap size between chunks
            - top_k: Number of top relevant chunks to return per query
        
    Returns:
        Batch search and retrieval results in the format:
        {
            "success": bool,
            "results": [
                {
                    "query": str,
                    "retrieved_chunks": List[str]
                },
                ...
            ]
        }
        
    Raises:
        HTTPException: If query list is empty
    """
    if not request.queries:
        raise HTTPException(status_code=400, detail="Query list cannot be empty")
    
    # 批量搜索并使用混合检索
    search_results = batch_search(
        request.queries, request.limit, request.batch_size, 
        request.max_retries, request.retry_sleep, 
        request.chunk_size, request.overlap, request.top_k
    )
    
    # 格式化返回结果
    formatted_results = []
    for query, result in zip(request.queries, search_results):
        formatted_results.append({
            "query": query,
            "retrieved_chunks": result
        })
    
    return {
        "success": True,
        "results": formatted_results
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("retriever:app", host="0.0.0.0", port=port, reload=False)
