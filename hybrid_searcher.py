import os
import pickle
import time
from enum import Enum
from typing import Dict, List, Optional, Tuple

import jieba
import numpy as np
from FlagEmbedding import FlagModel
from sklearn.feature_extraction.text import CountVectorizer


class DatasetType(Enum):
    FIQA = "fiqa"
    CUSTOM = "custom"


class JiebaTokenizer:
    """Jieba tokenizer for Chinese text segmentation."""
    
    def __call__(self, text: str) -> List[str]:
        """
        Tokenize text using Jieba.
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        return list(jieba.cut(text))


class BGERetriever:
    """
    BGE (Beijing Academy of Artificial Intelligence - General Embedding) Retriever.
    
    Uses dense embeddings for semantic similarity search.
    """

    def __init__(
        self,
        model_path: str,
        query_instruction: str = "Generate embeddings for the following text:",
        use_fp16: bool = True,
    ):
        """
        Initialize BGE retriever.
        
        Args:
            model_path: Path to BGE model (local path or Hugging Face model ID)
            query_instruction: Instruction prefix for query encoding
            use_fp16: Whether to use FP16 precision for faster inference
        """
        self.model_path = model_path
        self.query_instruction = query_instruction
        self.use_fp16 = use_fp16
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{local_rank}"

        self.model = FlagModel(
            self.model_path,
            query_instruction_for_retrieval=self.query_instruction,
            use_fp16=self.use_fp16,
            devices=device,
        )

        self.docs = None
        self.doc_embeddings = None

    def create_embeddings(self, text_list: List[str]) -> np.ndarray:
        """
        Convert text to embeddings using BGE model.
        
        Args:
            text_list: List of text strings
            
        Returns:
            Embedding matrix of shape (num_texts, embedding_dim)
        """
        embeddings = self.model.encode(text_list)
        # Convert to numpy array if it's not already
        return np.array(embeddings)

    def search_embeddings(
        self, 
        doc_embeddings: np.ndarray, 
        query_embeddings: np.ndarray, 
        top_k: int = 5
    ) -> List[List[Tuple[int, float]]]:
        """
        Compute cosine similarity between queries and documents.
        
        Args:
            doc_embeddings: Document embeddings, shape (num_docs, dim)
            query_embeddings: Query embeddings, shape (num_queries, dim)
            top_k: Number of top results to return per query
            
        Returns:
            List of top-k results for each query.
            Format: [[(doc_id, score), ...], [(doc_id, score), ...], ...]
        """
        doc_embeddings_norm = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        query_embeddings_norm = query_embeddings / np.linalg.norm(query_embeddings, axis=1, keepdims=True)

        similarities = np.dot(query_embeddings_norm, doc_embeddings_norm.T)

        results = []
        for query_similarities in similarities:
            top_indices = np.argsort(query_similarities)[-top_k:][::-1]
            top_scores = query_similarities[top_indices]

            query_results = list(zip(top_indices.tolist(), top_scores.tolist()))
            results.append(query_results)

        return results

    def calculate_scores(self, query: str, docs: List[str]) -> List[float]:
        """
        Calculate BGE similarity scores between query and documents.
        
        Args:
            query: Query string
            docs: List of document strings
            
        Returns:
            List of similarity scores
        """
        query_embedding = self.create_embeddings([query])
        docs_embedding = self.create_embeddings(docs)

        query_embedding_norm = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        docs_embedding_norm = docs_embedding / np.linalg.norm(docs_embedding, axis=1, keepdims=True)

        similarities = np.dot(query_embedding_norm, docs_embedding_norm.T)
        return similarities[0].tolist()

    def build_index(self, docs: List[str]):
        """
        Build BGE index from documents.
        
        Args:
            docs: List of document strings
        """
        self.docs = docs
        self.doc_embeddings = self.create_embeddings(docs)

    def retrieve(
        self, 
        query: str, 
        docs: Optional[List[str]] = None, 
        top_k: int = 5
    ) -> List[str]:
        """
        Retrieve most relevant documents for a query.
        
        Args:
            query: Query string
            docs: List of documents (uses indexed docs if None)
            top_k: Number of top documents to return
            
        Returns:
            List of retrieved document strings
            
        Raises:
            ValueError: If no documents are available for retrieval
        """
        current_docs = docs if docs is not None else self.docs
        if current_docs is None:
            raise ValueError("No documents available for retrieval. Please provide docs parameter or build index first.")

        query_embedding = self.create_embeddings([query])
        doc_embeddings = self.create_embeddings(current_docs)

        results = self.search_embeddings(doc_embeddings, query_embedding, top_k)[0]

        return [current_docs[doc_id] for doc_id, _ in results]

    def batch_retrieve(self, queries: List[str], docs_list: List[List[str]], top_k: int = 5) -> List[List[str]]:
        """批量检索，每个查询在对应的文档列表中搜索

        Args:
            queries (List[str]): 查询字符串列表
            docs_list (List[List[str]]): 每个查询对应的文档列表
            top_k (int): 每个查询返回的文档数量

        Returns:
            List[List[str]]: 每个查询的检索结果
        """
        if len(queries) != len(docs_list):
            raise ValueError("queries和docs_list的长度必须相同")

        results = []
        for query, docs in zip(queries, docs_list):
            result = self.retrieve(query, docs, top_k)
            results.append(result)

        return results


class BM25Retriever:
    """
    BM25 (Best Matching 25) Retriever.
    
    Implements sparse keyword-based retrieval using the BM25 algorithm.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever.
        
        Args:
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (document length normalization)
        """
        self.k1 = k1
        self.b = b
        self.vectorizer = None
        self.doc_term_matrix = None
        self.doc_lengths = None
        self.avg_doc_length = None
        self.docs = None

    def build_index(self, docs: List[str]):
        """
        Build BM25 index from documents.
        
        Args:
            docs: List of document strings
        """
        self.docs = docs

        self.vectorizer = CountVectorizer(tokenizer=JiebaTokenizer(), lowercase=False)
        self.doc_term_matrix = self.vectorizer.fit_transform(docs)

        self.doc_lengths = self.doc_term_matrix.sum(axis=1).A1
        self.avg_doc_length = np.mean(self.doc_lengths)

    def save_index(self, index_path: str):
        """
        Save BM25 index to file.
        
        Args:
            index_path: Path to save the index file
            
        Raises:
            ValueError: If index hasn't been built yet
        """
        if self.vectorizer is None:
            raise ValueError("Index not built yet. Call build_index() first.")

        index_data = {
            "vocabulary": self.vectorizer.vocabulary_,
            "doc_term_matrix": self.doc_term_matrix,
            "doc_lengths": self.doc_lengths,
            "avg_doc_length": self.avg_doc_length,
            "docs": self.docs,
        }
        with open(index_path, "wb") as f:
            pickle.dump(index_data, f)

    def load_index(self, index_path: str):
        """
        Load BM25 index from file.
        
        Args:
            index_path: Path to the index file
        """
        print(f"Loading BM25 index from {index_path}")
        with open(index_path, "rb") as f:
            index_data = pickle.load(f)

        # 重建vectorizer
        self.vectorizer = CountVectorizer(tokenizer=JiebaTokenizer(), lowercase=False)
        self.vectorizer.vocabulary_ = index_data["vocabulary"]

        # 恢复索引数据
        self.doc_term_matrix = index_data["doc_term_matrix"]
        self.doc_lengths = index_data["doc_lengths"]
        self.avg_doc_length = index_data["avg_doc_length"]
        self.docs = index_data["docs"]

    def retrieve(
        self, 
        query: str, 
        docs: Optional[List[str]] = None, 
        top_k: int = 5
    ) -> List[str]:
        """
        Retrieve documents using BM25 algorithm.
        
        Args:
            query: Query string
            docs: List of documents (uses indexed docs if None)
            top_k: Number of top documents to return
            
        Returns:
            List of documents ranked by relevance
            
        Raises:
            ValueError: If no documents are available for retrieval
        """
        current_docs = docs if docs is not None else self.docs
        if current_docs is None:
            raise ValueError("No documents available for retrieval. Please provide docs parameter or build index first.")

        if docs is not None or self.vectorizer is None:
            self.build_index(current_docs)

        if self.vectorizer is None or self.doc_term_matrix is None or self.doc_lengths is None or self.avg_doc_length is None:
            raise ValueError("Index not properly initialized. Call build_index() first.")

        query_terms = self.vectorizer.transform([query]).toarray()[0]
        query_term_indices = np.nonzero(query_terms)[0]

        if len(query_term_indices) == 0:
            return current_docs[:top_k]

        N = len(current_docs)
        doc_freqs = np.array((self.doc_term_matrix[:, query_term_indices] > 0).sum(axis=0))[0]
        idfs = np.log((N - doc_freqs + 0.5) / (doc_freqs + 0.5) + 1)

        doc_term_freqs = self.doc_term_matrix[:, query_term_indices].toarray()

        doc_lengths_reshaped = self.doc_lengths.reshape(-1, 1)
        doc_length_ratios = doc_lengths_reshaped / self.avg_doc_length

        numerator = doc_term_freqs * (self.k1 + 1)
        denominator = doc_term_freqs + self.k1 * (1 - self.b + self.b * doc_length_ratios)
        scores = np.sum(idfs * (numerator / denominator), axis=1)

        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [current_docs[i] for i in top_indices]

    def batch_retrieve(self, queries: List[str], docs_list: List[List[str]], top_k: int = 5) -> List[List[str]]:
        """批量检索，每个查询在对应的文档列表中搜索

        Args:
            queries (List[str]): 查询字符串列表
            docs_list (List[List[str]]): 每个查询对应的文档列表
            top_k (int): 每个查询返回的文档数量

        Returns:
            List[List[str]]: 每个查询的检索结果
        """
        if len(queries) != len(docs_list):
            raise ValueError("queries和docs_list的长度必须相同")

        results = []
        for query, docs in zip(queries, docs_list):
            result = self.retrieve(query, docs, top_k)
            results.append(result)

        return results

class HybridRetriever:
    """
    Hybrid Retriever combining BGE (dense) and BM25 (sparse) methods.
    
    This retriever combines the strengths of both approaches:
    - BGE provides semantic similarity through dense embeddings
    - BM25 provides lexical matching through sparse keyword search
    
    Documents are ranked by weighted combination of both scores.
    """

    def __init__(
        self,
        bge_retriever: BGERetriever = None,
        bm25_retriever: BM25Retriever = None,
        dense_weight: float = 0.5,
    ):
        """
        Initialize HybridRetriever.
        
        Args:
            bge_retriever: BGE dense retriever instance
            bm25_retriever: BM25 sparse retriever instance
            dense_weight: Weight for dense retrieval score in range [0.0, 1.0].
                         Sparse weight is automatically calculated as (1 - dense_weight).
                         
        Raises:
            ValueError: If dense_weight is not in [0.0, 1.0]
            AssertionError: If retrievers are not provided
        """
        if not (0.0 <= dense_weight <= 1.0):
            raise ValueError("dense_weight 必须在 [0.0, 1.0] 范围内")

        self.bge_retriever = bge_retriever
        self.bm25_retriever = bm25_retriever
        assert self.bge_retriever is not None, "BGE retriever must be provided."
        assert self.bm25_retriever is not None, "BM25 retriever must be provided."

        self.dense_weight = dense_weight
        self.sparse_weight = 1 - dense_weight
        self.docs: List[str] = []

    def build_index(self, docs: List[str]):
        """
        Build indices for both dense and sparse retrievers.
        
        Args:
            docs: List of document strings to index
        """
        self.docs = docs

        self.bge_retriever.build_index(docs)
        self.bm25_retriever.build_index(docs)

    def _dense_search_with_docs(
        self, 
        query: str, 
        docs: List[str], 
        top_k: int
    ) -> List[Tuple[int, float]]:
        """
        Perform dense retrieval on given documents.
        
        Args:
            query: Query string
            docs: List of document strings
            top_k: Number of top results to return
            
        Returns:
            List of (document_id, similarity_score) tuples
        """
        query_embedding = self.bge_retriever.create_embeddings([query])
        doc_embeddings = self.bge_retriever.create_embeddings(docs)
        results = self.bge_retriever.search_embeddings(doc_embeddings, query_embedding, top_k)[0]
        return results

    def _batch_dense_search_with_docs(self, queries: List[str], docs_list: List[List[str]], top_k: int) -> List[List[Tuple[int, float]]]:
        """
        在给定文档列表上执行批量稠密检索

        Args:
            queries (List[str]): 查询字符串列表
            docs_list (List[List[str]]): 每个查询对应的文档列表
            top_k (int): 每个查询返回的候选项数量

        Returns:
            List[List[Tuple[int, float]]]: 每个查询的结果列表
        """
        batch_results = []
        for query, docs in zip(queries, docs_list):
            results = self._dense_search_with_docs(query, docs, top_k)
            batch_results.append(results)
        return batch_results

    def _sparse_search_with_docs(self, query: str, docs: List[str], top_k: int) -> List[Tuple[int, float]]:
        """
        直接在给定文档上执行稀疏检索

        Args:
            query (str): 查询字符串
            docs (List[str]): 文档列表
            top_k (int): 返回的候选项数量

        Returns:
            List[Tuple[int, float]]: 包含 (文档ID, BM25分数) 元组的列表
        """
        temp_vectorizer = CountVectorizer(tokenizer=JiebaTokenizer(), lowercase=False)
        doc_term_matrix = temp_vectorizer.fit_transform(docs)
        doc_lengths = doc_term_matrix.sum(axis=1).A1
        avg_doc_length = np.mean(doc_lengths)

        query_terms = temp_vectorizer.transform([query]).toarray()[0]
        query_term_indices = np.nonzero(query_terms)[0]

        if len(query_term_indices) == 0:
            return []

        N = len(docs)
        doc_freqs = np.array((doc_term_matrix[:, query_term_indices] > 0).sum(axis=0))[0]
        idfs = np.log((N - doc_freqs + 0.5) / (doc_freqs + 0.5) + 1)

        doc_term_freqs = doc_term_matrix[:, query_term_indices].toarray()

        doc_lengths_reshaped = doc_lengths.reshape(-1, 1)
        doc_length_ratios = doc_lengths_reshaped / avg_doc_length

        numerator = doc_term_freqs * (self.bm25_retriever.k1 + 1)
        denominator = doc_term_freqs + self.bm25_retriever.k1 * (1 - self.bm25_retriever.b + self.bm25_retriever.b * doc_length_ratios)
        scores = np.sum(idfs * (numerator / denominator), axis=1)

        top_indices = np.argsort(scores)[-top_k:][::-1]
        top_scores = scores[top_indices]

        return list(zip(top_indices.tolist(), top_scores.tolist()))

    def _batch_sparse_search_with_docs(self, queries: List[str], docs_list: List[List[str]], top_k: int) -> List[List[Tuple[int, float]]]:
        """
        在给定文档列表上执行批量稀疏检索

        Args:
            queries (List[str]): 查询字符串列表
            docs_list (List[List[str]]): 每个查询对应的文档列表
            top_k (int): 每个查询返回的候选项数量

        Returns:
            List[List[Tuple[int, float]]]: 每个查询的结果列表
        """
        batch_results = []
        for query, docs in zip(queries, docs_list):
            results = self._sparse_search_with_docs(query, docs, top_k)
            batch_results.append(results)
        return batch_results

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """
        内部方法：执行BGE稠密检索并返回带分数的文档ID。

        Args:
            query (str): 查询字符串。
            top_k (int): 返回的候选项数量。

        Returns:
            List[Tuple[int, float]]: 一个包含 (文档ID, 相似度分数) 元组的列表。
        """
        query_embedding = self.bge_retriever.create_embeddings([query])
        results = self.bge_retriever.search_embeddings(self.bge_retriever.doc_embeddings, query_embedding, top_k)[0]
        return results

    def _batch_dense_search(self, queries: List[str], top_k: int) -> List[List[Tuple[int, float]]]:
        """
        内部方法：执行BGE稠密批量检索并返回带分数的文档ID列表。

        Args:
            queries (List[str]): 查询字符串列表。
            top_k (int): 每个查询返回的候选项数量。

        Returns:
            List[List[Tuple[int, float]]]: 每个查询的结果列表，其中包含(文档ID, 分数)元组。
        """
        query_embeddings = self.bge_retriever.create_embeddings(queries)
        batch_results = self.bge_retriever.search_embeddings(self.bge_retriever.doc_embeddings, query_embeddings, top_k)
        return batch_results

    def _sparse_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """
        内部方法：执行BM25稀疏检索并返回带分数的文档ID。
        注意：此方法复制了 BM25Retriever 中的核心评分逻辑，以便在不修改
              原类的情况下获取原始分数。

        Args:
            query (str): 查询字符串。
            top_k (int): 返回的候选项数量。

        Returns:
            List[Tuple[int, float]]: 一个包含 (文档ID, BM25分数) 元组的列表。
        """
        bm25 = self.bm25_retriever
        if bm25.vectorizer is None or bm25.doc_term_matrix is None:
            raise ValueError("BM25 index has not been built. Call build_index() first.")

        query_terms = bm25.vectorizer.transform([query]).toarray()[0]
        query_term_indices = np.nonzero(query_terms)[0]

        if len(query_term_indices) == 0:
            return []

        N = len(bm25.docs)
        doc_freqs = np.array((bm25.doc_term_matrix[:, query_term_indices] > 0).sum(axis=0))[0]
        idfs = np.log((N - doc_freqs + 0.5) / (doc_freqs + 0.5) + 1)

        doc_term_freqs = bm25.doc_term_matrix[:, query_term_indices].toarray()

        doc_lengths_reshaped = bm25.doc_lengths.reshape(-1, 1)
        doc_length_ratios = doc_lengths_reshaped / bm25.avg_doc_length

        numerator = doc_term_freqs * (bm25.k1 + 1)
        denominator = doc_term_freqs + bm25.k1 * (1 - bm25.b + bm25.b * doc_length_ratios)
        scores = np.sum(idfs * (numerator / denominator), axis=1)

        top_indices = np.argsort(scores)[-top_k:][::-1]
        top_scores = scores[top_indices]

        return list(zip(top_indices.tolist(), top_scores.tolist()))

    def _batch_sparse_search(self, queries: List[str], top_k: int) -> List[List[Tuple[int, float]]]:
        """
        内部方法：对查询列表执行BM25稀疏检索。

        Args:
            queries (List[str]): 查询字符串列表。
            top_k (int): 每个查询要返回的候选项数量。

        Returns:
            List[List[Tuple[int, float]]]: 每个查询的结果列表。
        """
        return [self._sparse_search(query, top_k) for query in queries]

    def _normalize_scores(self, results: List[Tuple[int, float]]) -> Dict[int, float]:
        """
        将检索结果的分数归一化到 [0, 1] 区间。
        与 HybridRetriever 中的实现保持一致。
        """
        if not results:
            return {}
        scores = [score for _, score in results]
        min_score, max_score = min(scores), max(scores)

        if max_score == min_score:
            return {doc_id: 1.0 for doc_id, _ in results}

        return {doc_id: (score - min_score) / (max_score - min_score) for doc_id, score in results}

    def retrieve(self, query: str, docs: Optional[List[str]] = None, top_k: int = 5) -> List[str]:
        """
        使用混合加权策略检索与查询最相关的文档。

        Args:
            query (str): 查询字符串。
            docs (Optional[List[str]]): 文档列表，如果为None则使用构建索引时的文档。
            top_k (int, optional): 最终返回的顶部文档数量。默认为 5。

        Raises:
            ValueError: 如果没有文档可供检索，则抛出此异常。

        Returns:
            List[str]: 检索到的最相关的文档列表。
        """
        current_docs = docs if docs is not None else self.docs
        if current_docs is None:
            raise ValueError("No documents available for retrieval. Please provide docs parameter or build index first.")

        candidate_k = max(top_k * 5, 20)

        if docs is not None:
            dense_results = self._dense_search_with_docs(query, docs, top_k=candidate_k)
            sparse_results = self._sparse_search_with_docs(query, docs, top_k=candidate_k)
        else:
            if not self.docs:
                raise ValueError("索引为空，请先调用 'build_index' 方法或提供 docs 参数。")
            dense_results = self._dense_search(query, top_k=candidate_k)
            sparse_results = self._sparse_search(query, top_k=candidate_k)

        norm_dense_scores = self._normalize_scores(dense_results)
        norm_sparse_scores = self._normalize_scores(sparse_results)

        combined_scores = {}
        all_doc_ids = set(norm_dense_scores.keys()) | set(norm_sparse_scores.keys())

        for doc_id in all_doc_ids:
            dense_score = norm_dense_scores.get(doc_id, 0.0)
            sparse_score = norm_sparse_scores.get(doc_id, 0.0)
            combined_scores[doc_id] = (self.dense_weight * dense_score) + (self.sparse_weight * sparse_score)

        sorted_docs = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)

        final_doc_ids = [doc_id for doc_id, _ in sorted_docs[:top_k]]
        return [current_docs[doc_id] for doc_id in final_doc_ids]

    def batch_retrieve(
        self,
        queries: List[str],
        docs_list: Optional[List[List[str]]] = None,
        top_k: int = 3,
    ) -> List[List[str]]:
        """
        使用混合加权策略批量检索与查询列表最相关的文档。

        Args:
            queries (List[str]): 查询字符串的列表。
            docs_list (Optional[List[List[str]]]): 每个查询对应的文档列表，如果为None则所有查询使用构建索引时的文档。
            top_k (int, optional): 为每个查询返回的顶部文档数量。默认为 5。

        Raises:
            ValueError: 如果没有文档可供检索，则抛出此异常。

        Returns:
            List[List[str]]: 一个列表，其中每个子列表包含对应查询的检索文档。
        """
        num_queries = len(queries)

        if docs_list is not None:
            if len(queries) != len(docs_list):
                raise ValueError("queries和docs_list的长度必须相同")

            final_results_batch = []
            candidate_k = max(top_k * 5, 20)
            batch_dense_results = self._batch_dense_search_with_docs(queries, docs_list, top_k=candidate_k)
            batch_sparse_results = self._batch_sparse_search_with_docs(queries, docs_list, top_k=candidate_k)

            for i in range(num_queries):
                dense_results = batch_dense_results[i]
                sparse_results = batch_sparse_results[i]
                current_docs = docs_list[i]

                norm_dense_scores = self._normalize_scores(dense_results)
                norm_sparse_scores = self._normalize_scores(sparse_results)

                combined_scores = {}
                all_doc_ids = set(norm_dense_scores.keys()) | set(norm_sparse_scores.keys())

                for doc_id in all_doc_ids:
                    dense_score = norm_dense_scores.get(doc_id, 0.0)
                    sparse_score = norm_sparse_scores.get(doc_id, 0.0)
                    combined_scores[doc_id] = (self.dense_weight * dense_score) + (self.sparse_weight * sparse_score)

                sorted_docs = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)

                final_doc_ids = [doc_id for doc_id, _ in sorted_docs[:top_k]]
                retrieved_docs = [current_docs[doc_id] for doc_id in final_doc_ids]
                final_results_batch.append(retrieved_docs)

            return final_results_batch
        else:
            if not self.docs:
                raise ValueError("索引为空，请先调用 'build_index' 方法或提供 docs_list 参数。")

            final_results_batch = []

            candidate_k = max(top_k * 5, 20)
            batch_dense_results = self._batch_dense_search(queries, top_k=candidate_k)
            batch_sparse_results = self._batch_sparse_search(queries, top_k=candidate_k)

            for i in range(num_queries):
                dense_results = batch_dense_results[i]
                sparse_results = batch_sparse_results[i]

                norm_dense_scores = self._normalize_scores(dense_results)
                norm_sparse_scores = self._normalize_scores(sparse_results)

                combined_scores = {}
                all_doc_ids = set(norm_dense_scores.keys()) | set(norm_sparse_scores.keys())

                for doc_id in all_doc_ids:
                    dense_score = norm_dense_scores.get(doc_id, 0.0)
                    sparse_score = norm_sparse_scores.get(doc_id, 0.0)
                    combined_scores[doc_id] = (self.dense_weight * dense_score) + (self.sparse_weight * sparse_score)

                sorted_docs = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)

                final_doc_ids = [doc_id for doc_id, _ in sorted_docs[:top_k]]
                retrieved_docs = [self.docs[doc_id] for doc_id in final_doc_ids]
                final_results_batch.append(retrieved_docs)

            return final_results_batch


if __name__ == "__main__":
    import time

    bge_retriever = BGERetriever()
    bm25_retriever = BM25Retriever()
    retriever = HybridRetriever(bge_retriever, bm25_retriever)

    from dataset import Dataset

    docs = ['Python是一种广泛使用的高级编程语言，具有简洁易读的语法和强大的库支持。',
            '机器学习是人工智能的一个分支，旨在通过数据和算法使计算机系统能够自动改进性能。',
            '深度学习是机器学习的一个子领域，利用多层神经网络来建模复杂的数据模式。',
            '自然语言处理（NLP）是计算机科学和人工智能的一个领域，专注于计算机与人类语言的交互。']

    # 测试单查询检索
    query = '什么是机器学习？'
    start = time.time()
    results = retriever.retrieve(query, docs, top_k=3)
    print("单查询检索结果:", results)
    end = time.time()
    print(f"检索耗时: {end - start:.4f}秒")

    # 测试批量检索 - 每个查询在不同的文档集合中搜索
    queries = ['什么是机器学习？', 'Python语言的特点是什么？']
    docs_list = [docs, docs]  # 每个查询在不同的文档子集中搜索
    start = time.time()
    batch_results = retriever.batch_retrieve(queries, docs_list, top_k=3)
    print("批量检索结果:", batch_results)
    print(f"批量检索耗时: {time.time() - start:.4f}秒")
