# WebRAG-Retriever

An intelligent web search enhancement service that adds **chunking** and **reranking** capabilities to traditional web search results. By breaking down web pages into manageable chunks and applying hybrid retrieval techniques, this service extracts the most relevant text segments for your queries.

## 🎯 What Does This Do?

Traditional web search returns entire web pages. **WebRAG-Retriever** goes further:

1. **Fetches** web search results from Serper API
2. **Converts** web pages to clean markdown (via Jina.ai)
3. **Chunks** the content into smaller, digestible segments
4. **Reranks** chunks using hybrid retrieval (BGE + BM25)
5. **Returns** only the most relevant text blocks for your query

Perfect for RAG (Retrieval-Augmented Generation) pipelines where you need precise, relevant context rather than entire web pages.

## ✨ Key Features

- **🔍 Chunk and Rerank after Web Search**: Enhances search results by breaking them into chunks and re-evaluating their relevance
- **📊 Hybrid Reranking**: Combines semantic (BGE) and lexical (BM25) matching for superior relevance
- **⚡ Batch Processing**: Process multiple queries in parallel for efficiency
- **🚀 FastAPI Service**: Production-ready REST API
- **🔧 Highly Configurable**: Adjust chunk size, top-k results, retrieval weights, and more

## 🏗️ Architecture

```
Query → Web Search (Serper) → Content Fetch (Jina.ai) → Chunking → Hybrid Reranking → Top-K Chunks
→ BGE (Semantic) & BM25 (Lexical)
```

## 📦 Installation

```bash
# 1. Clone the repository
git clone https://github.com/meiotoufa/WebRAG-Retriever.git
cd WebRAG-Retriever

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### Starting the Service

```bash
# Make sure your virtual environment is activated
python retriever.py
```

The service starts on `http://localhost:8000` by default. Change the port:
```bash
PORT=8080 python retriever.py
```

### Quick Test

```bash
# Run the test script
python test_retriever.py
```

## ⚙️ Configuration

### config.yaml Parameters

```yaml
# Path to your Serper API key file
serper_api_key_path: serper.key

# BGE model path (local or Hugging Face model ID)
bge_model_path: BAAI/bge-large-zh-v1.5

# Jina.ai reader API authentication
request_header: 
  'Authorization': 'Bearer your_jina_api_token_here'
```

### Chunking & Reranking Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `chunk_size` | Size of text chunks (characters) | 1000 | 100-5000 |
| `overlap` | Character overlap between chunks | 200 | 0-500 |
| `top_k` | Number of chunks to return | 3 | 1-20 |
| `limit` | Web search results per query | 10 | 1-50 |
| `batch_size` | Parallel query processing | 32 | 1-100 |

**Tuning Tips:**
- **Larger `chunk_size`**: Better for long-form context, but less precise
- **More `overlap`**: Better context continuity, but more redundancy
- **Higher `top_k`**: More comprehensive results, but potentially more noise
- **Optimal for RAG**: `chunk_size=1000`, `overlap=200`, `top_k=3`

## 🔑 API Keys Required

### 1. Serper API (Required)
For web search functionality.

- **Get your key**: [serper.dev](https://serper.dev/)
- **Storage**: Create `serper.key` file in project root
- **Usage**: ~50 free searches, then paid plans available

### 2. Jina.ai Reader API (Optional)
For enhanced web content extraction. The service works without it but may have limitations.

- **Get your key**: [jina.ai](https://jina.ai/)
- **Configuration**: Add to `config.yaml` under `request_header`
- **Usage**: Free tier available

## 📂 Project Structure

```
WebRAG-Retriever/
├── retriever.py              # FastAPI service (main entry point)
├── hybrid_searcher.py        # Hybrid retrieval implementation
│   ├── BGERetriever          # Dense semantic retrieval
│   ├── BM25Retriever         # Sparse keyword matching
│   └── HybridRetriever       # Combined reranking
├── log.py                    # Logging utilities
├── test_retriever.py         # Test script
├── config.yaml.example       # Configuration template
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## 🙏 Acknowledgments

- **[BGE Embeddings](https://github.com/FlagOpen/FlagEmbedding)** - High-quality Chinese/English embeddings
- **[Serper API](https://serper.dev/)** - Fast and reliable web search
- **[Jina.ai](https://jina.ai/)** - Web content extraction and conversion
- **[uv](https://github.com/astral-sh/uv)** - Fast Python package management

---

**Star ⭐ this repo if you find it useful!**
