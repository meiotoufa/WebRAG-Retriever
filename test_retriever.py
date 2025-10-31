"""
Test script for WebRAG Retriever Service

This script tests the health check and search endpoints of the retriever service.

Usage:
    1. Start the retriever service: python retriever.py
    2. Run this test script: python test_retriever.py

Author: WebRAG Team
License: MIT
"""

import json
import requests


# Test configuration
BASE_URL = "http://localhost:8000"
TEST_QUERIES = [
    "basic python character string operations",
    "What is the capital of France?",
]

def test_health_check():
    """Test the health check endpoint."""
    print("=== Testing Health Check ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def test_search():
    """Test the search endpoint with sample queries."""
    print("=== Testing Search Endpoint ===")

    
    payload = {
        "queries": TEST_QUERIES,
        "limit": 5,
        "batch_size": 2,
        "max_retries": 2,
        "retry_sleep": 1.0,
        "chunk_size": 1024,
        "overlap": 256,
        "top_k": 3
    }
    
    print(f"Request Payload: {json.dumps(payload, ensure_ascii=False, indent=2)}")
    print()
    
    try:
        response = requests.post(
            f"{BASE_URL}/search",
            json=payload,
            timeout=300  # 5 minutes timeout
        )
        print(f"Status Code: {response.status_code}")
        print("Response:")
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"Request failed: {str(e)}")


if __name__ == "__main__":
    print("Starting WebRAG Retriever Service Tests...")
    print()
    
    # Test health check
    try:
        test_health_check()
    except Exception as e:
        print(f"Health check failed: {str(e)}")
        print("Please ensure the service is running (command: python retriever.py)")
        exit(1)
    
    # Test search functionality
    test_search()
    
    print("Tests completed!")
