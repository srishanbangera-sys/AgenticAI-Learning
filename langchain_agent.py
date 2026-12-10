# =====================================================================
# STANDARD & THIRD-PARTY LIBRARY IMPORTS
# =====================================================================

# Provides operating-system-level interactions (e.g., environment variable lookups).
import os

# Regular expressions module used for parsing and validating inline citation tags.
import re

# High-performance numerical library used for sorting rank scores and vector arrays.
import numpy as np

# Lightweight, open-source embedded vector database for dense vector storage and querying.
import chromadb

# Imports Bi-Encoder (SentenceTransformer) and Cross-Encoder architectures from sentence_transformers.
from sentence_transformers import SentenceTransformer, CrossEncoder

# Okapi BM25 implementation for lexical / keyword frequency matching.
from rank_bm25 import BM25Okapi

# Text splitting utility that splits across structural characters (paragraphs, sentences) to preserve context.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Official Google GenAI SDK client for connecting to Gemini models.
from google import genai

# Types definition module for setting inference configurations like temperature and system instructions.
from google.genai import types


# =====================================================================
# 1. RAW DOCUMENT CORPUS (Technical Manual Excerpts)
# =====================================================================

# Defines the static source-of-truth manual records simulating an enterprise knowledge base.
RAW_DOCUMENTS = [
    {
        # Unique identifier representing the document manual code.
        "doc_id": "MAN-H400",
        # Structural heading or section title within the manual.
        "section": "Pressure Calibration",
        # Physical or virtual page number for citation tracking.
        "page": 12,
        # The actual raw text content containing operational and calibration thresholds.
        "content": (
            "Hydraulics Unit H-400: The primary pressure relief valve PRV-1 must be calibrated "
            "to 3,200 PSI (+/- 50 PSI). Operating above 3,300 PSI causes rapid cavitation inside "
            "the secondary manifold. Check O-ring elastomeric seals every 200 operational hours."
        ),
    },
    {
        # Second manual entry: emergency protocol documentation.
        "doc_id": "MAN-H400",
        "section": "Emergency Thermal Protocol",
        "page": 14,
        "content": (
            "Hydraulics Unit H-400: If fluid core temperature exceeds 85°C, immediate shutdown is mandatory. "
            "Procedure: 1. Disengage the master drive clutch. 2. Cut auxiliary power via breaker CB-12 "
            "within 5 seconds. 3. Manually open vent valve DV-01. Do not attempt pump restart until fluid "
            "cools below 50°C."
        ),
    },
    {
        # Electrical switchgear entry: cross-referenced auxiliary breaker information.
        "doc_id": "MAN-E200",
        "section": "Power Distribution & Switchgear",
        "page": 4,
        "content": (
            "Electrical Distribution Panel: Breaker CB-12 regulates 480V 3-phase auxiliary power "
            "routing directly to H-series hydraulic actuators. Tripping CB-12 isolates all auxiliary circuits "
            "without disrupting primary telemetry feeds."
        ),
    },
    {
        # General maintenance entry: distractor chunk regarding oil specifications.
        "doc_id": "MAN-G100",
        "section": "Lubrication Schedule",
        "page": 2,
        "content": (
            "General Maintenance: ISO VG 46 hydraulic oil is the certified lubricant for standard ambient "
            "operations between -10°C and 40°C. Never mix synthetic polyol esters with standard mineral oils."
        ),
    },
]


# =====================================================================
# 2. CHUNKING & RECURSIVE TEXT SPLITTING
# =====================================================================

# Function to recursively break down long documents into manageable chunks without breaking sentences.
def chunk_documents(raw_docs: list[dict], chunk_size: int = 180, overlap: int = 30) -> list[dict]:
    # Instantiates the recursive character splitter with defined target size and overlap window.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # Target maximum characters per chunk.
        chunk_overlap=overlap,        # Shared token overlap between contiguous chunks to preserve context boundaries.
        separators=["\n\n", "\n", ". ", " ", ""]  # Priority order: paragraphs first, sentences next, fallback to words.
    )
    
    # Storage list for holding the chunk dictionaries with metadata attached.
    chunked_records = []
    
    # Iterate through each manual in the raw document collection.
    for doc in raw_docs:
        # Split the current document's content string into a list of sub-strings.
        chunks = splitter.split_text(doc["content"])
        
        # Enumerate each generated sub-string to maintain a local index.
        for idx, text in enumerate(chunks):
            # Construct a deterministic, globally unique ID for this specific chunk.
            chunk_id = f"{doc['doc_id']}_p{doc['page']}_c{idx}"
            
            # Append the chunk along with its traceable source metadata.
            chunked_records.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "section": doc["section"],
                "page": doc["page"],
                "text": text
            })
            
    # Return the flattened list of structured chunks.
    return chunked_records


# =====================================================================
# 3. DENSE INDEXING (ChromaDB + SentenceTransformers)
# =====================================================================

# Encapsulates ChromaDB operations and local dense vector embedding creation.
class DenseVectorStore:
    def __init__(self, collection_name: str = "technical_docs"):
        # Load a 384-dimensional bi-encoder embedding model locally on CPU/GPU.
        self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize an in-memory client session for ChromaDB.
        self.chroma_client = chromadb.Client()
        
        # Create (or fetch if existing) a vector collection configured for cosine similarity space.
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    # Ingestion method to embed passages and register them inside ChromaDB.
    def populate(self, chunks: list[dict]):
        # Extract raw text strings from the chunk dictionary objects.
        texts = [c["text"] for c in chunks]
        
        # Convert all passage texts into 384-dimensional dense vectors and convert NumPy array to Python list.
        embeddings = self.encoder.encode(texts, show_progress_bar=False).tolist()
        
        # Store embeddings, IDs, raw text, and metadata inside the HNSW index of ChromaDB.
        self.collection.add(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{
                "doc_id": c["doc_id"],
                "section": c["section"],
                "page": c["page"]
            } for c in chunks]
        )

    # Queries the ChromaDB collection using cosine similarity against the query embedding.
    def query(self, query_text: str, n_results: int) -> dict:
        # Convert the user query into a single 384-dimensional dense vector.
        q_emb = self.encoder.encode([query_text], show_progress_bar=False).tolist()
        
        # Execute nearest-neighbor vector search and return the top-n closest matches.
        return self.collection.query(query_embeddings=q_emb, n_results=n_results)


# =====================================================================
# 4. HYBRID SEARCH (Dense + BM25 Sparse with Reciprocal Rank Fusion)
# =====================================================================

# Hybrid retriever merging exact keyword hits (BM25) with semantic vector hits (Dense).
class HybridRetriever:
    def __init__(self, chunks: list[dict], dense_store: DenseVectorStore):
        # Cache chunk references and the dense vector database handle.
        self.chunks = chunks
        self.dense_store = dense_store
        
        # Hash map for fast $O(1)$ lookups from chunk ID to chunk dictionary.
        self.doc_map = {c["chunk_id"]: c for c in chunks}
        
        # Lowercase and whitespace-tokenize corpus text for lexical BM25 indexing.
        self.tokenized_corpus = [c["text"].lower().split() for c in chunks]
        
        # Fit BM25Okapi scoring indices over the tokenized corpus.
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    # Hybrid retrieval using Reciprocal Rank Fusion (RRF).
    def retrieve(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
        # Count total elements available in the corpus.
        total_chunks = len(self.chunks)

        # 1. Fetch dense ranks by querying all chunks in the vector collection.
        dense_res = self.dense_store.query(query, n_results=total_chunks)
        
        # Extract the ordered list of IDs sorted by cosine similarity.
        dense_ranked_ids = dense_res["ids"][0]
        
        # Map each chunk ID to its zero-indexed dense rank ($0, 1, 2, ...$).
        dense_ranks = {cid: rank for rank, cid in enumerate(dense_ranked_ids)}

        # 2. Compute BM25 scores for the tokenized query string.
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Sort indices in descending order based on lexical BM25 scores.
        bm25_ranked_indices = np.argsort(bm25_scores)[::-1]
        
        # Map each chunk ID to its zero-indexed BM25 rank.
        bm25_ranks = {
            self.chunks[idx]["chunk_id"]: rank
            for rank, idx in enumerate(bm25_ranked_indices)
        }

        # 3. Reciprocal Rank Fusion (RRF) calculation.
        fused_scores = {}
        for c in self.chunks:
            cid = c["chunk_id"]
            # Retrieve ranks; default to rank 999 if somehow missing.
            r_dense = dense_ranks.get(cid, 999)
            r_sparse = bm25_ranks.get(cid, 999)
            
            # Apply RRF formula: Score = 1/(k + rank_dense) + 1/(k + rank_sparse).
            # Adding 1 converts zero-based index to 1-based rank.
            rrf_score = (1.0 / (rrf_k + r_dense + 1)) + (1.0 / (rrf_k + r_sparse + 1))
            fused_scores[cid] = rrf_score

        # Sort chunk IDs in descending order by combined RRF score and slice top-k.
        sorted_ids = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        
        # Assemble final result list with attached RRF scores.
        results = []
        for cid, score in sorted_ids:
            item = dict(self.doc_map[cid])
            item["rrf_score"] = round(score, 5)
            results.append(item)
            
        return results


# =====================================================================
# 5. CROSS-ENCODER RERANKER
# =====================================================================

# Precision reranker using a joint self-attention Cross-Encoder network.
class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        # Load pre-trained MS MARCO cross-encoder model checkpoint.
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_n: int = 2) -> list[dict]:
        if not candidates or top_n <= 0:
            return []

        # Formulate query-document sentence pairs: [[Query, Doc1], [Query, Doc2], ...].
        pairs = [[query, c["text"]] for c in candidates]
        
        # Compute joint cross-attention relevance scores across all token pairs simultaneously.
        scores = self.model.predict(pairs)
        
        if len(scores) != len(candidates):
            raise ValueError("Cross-encoder returned an unexpected number of scores")

        # Keep retrieval results unchanged when adding scores for this query.
        scored = [
            {**candidate, "cross_encoder_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]

        # Sort candidate chunks in descending order of cross-encoder relevance score.
        reranked = sorted(scored, key=lambda x: x["cross_encoder_score"], reverse=True)
        
        # Return only the top-n highest scoring chunks.
        return reranked[:top_n]


# =====================================================================
# 6. LLM GENERATION & CITATION VERIFICATION (Gemini SDK)
# =====================================================================

# Strict system instruction forcing deterministic grounded generation and citation formatting.
SYSTEM_INSTRUCTION = """You are an engineering assistant for industrial equipment manuals.
Answer the user's question accurately using ONLY the supplied text chunks.
Rules:
1. Every factual statement MUST cite its source in brackets: [DocID-pPage], e.g. [MAN-H400-p14].
2. Never cite a source that was not provided in the context.
3. If the context does not explicitly provide the complete answer, state:
   "Insufficient documentation provided in active manuals."
"""

# Generates answer using Gemini model constrained to provided context chunks.
def generate_grounded_answer(query: str, chunks: list[dict]) -> str:
    # Initialize the Google GenAI client (picks up GEMINI_API_KEY from environment).
    gemini_client = genai.Client()
    
    # Format each chunk into an auditable context block with an identifiable citation tag.
    context_sections = []
    for c in chunks:
        citation_tag = f"[{c['doc_id']}-p{c['page']}]"
        context_sections.append(
            f"SOURCE {citation_tag} (Section: {c['section']}):\n{c['text']}"
        )
    formatted_context = "\n\n".join(context_sections)

    # Construct the final user prompt wrapping both context and query.
    prompt = (
        f"CONTEXT SNIPPETS:\n{formatted_context}\n\n"
        f"USER QUESTION: {query}\n\n"
        f"GROUNDED ANSWER WITH CITATIONS:"
    )

    # Call Gemini 2.5 Flash with zero temperature to suppress creative hallucination.
    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0  # Greedy decoding for reproducible, grounded output.
        )
    )
    # Return trimmed textual response.
    return response.text.strip()


# Programmatic citation audit verifying model citations against real source IDs.
def audit_citations(generated_answer: str, allowed_chunks: list[dict]) -> dict:
    # Construct the ground-truth set of valid citation strings present in the context.
    valid_source_keys = {f"{c['doc_id']}-p{c['page']}" for c in allowed_chunks}
    
    # Extract all bracketed citation patterns (e.g., [MAN-H400-p14]) from the generated answer.
    extracted_tags = set(re.findall(r"\[([A-Za-z0-9\-]+-p\d+)\]", generated_answer))
    
    # Set difference: tags generated by LLM that do NOT exist in the source context.
    hallucinated = extracted_tags - valid_source_keys
    
    # Set intersection: tags generated by LLM that match valid source contexts.
    verified = extracted_tags.intersection(valid_source_keys)

    # Return structured validation report dictionary.
    return {
        "status": "PASS" if len(hallucinated) == 0 and len(verified) > 0 else "FAIL",
        "verified_citations": sorted(list(verified)),
        "hallucinated_citations": sorted(list(hallucinated)),
        "total_citations_found": len(extracted_tags)
    }


# =====================================================================
# 7. MAIN EXECUTION PIPELINE
# =====================================================================

def main():
    # Step 1: Chunk raw manuals into smaller, overlapping semantic segments.
    print("=== 1. Chunking Documents ===")
    chunks = chunk_documents(RAW_DOCUMENTS)
    print(f"Generated {len(chunks)} chunks from {len(RAW_DOCUMENTS)} documents.\n")

    # Step 2: Index generated chunks into ChromaDB using dense embeddings.
    print("=== 2. Indexing in Dense Vector Store (ChromaDB) ===")
    dense_store = DenseVectorStore()
    dense_store.populate(chunks)
    print("Dense vectors indexed with cosine distance.\n")

    # Step 3: Define a high-stakes, specific technical inquiry.
    user_query = "What exact steps must be taken if the hydraulic fluid temperature exceeds 85 degrees C?"
    print(f"=== 3. Query: '{user_query}' ===\n")

    # Step 4: Run hybrid retrieval (BM25 + Dense) with RRF fusion.
    print("=== 4. Hybrid Retrieval (Dense + BM25 with RRF) ===")
    retriever = HybridRetriever(chunks, dense_store)
    candidate_chunks = retriever.retrieve(user_query, top_k=3)
    for c in candidate_chunks:
        print(f"  - [{c['chunk_id']}] RRF Score: {c['rrf_score']} | {c['text'][:60]}...")
    print()

    # Step 5: Filter and re-score candidates with the Cross-Encoder.
    print("=== 5. Cross-Encoder Reranking ===")
    reranker = CrossEncoderReranker()
    reranked_chunks = reranker.rerank(user_query, candidate_chunks, top_n=2)
    for c in reranked_chunks:
        print(f"  - [{c['chunk_id']}] Cross-Encoder Score: {c['cross_encoder_score']:.4f}")
    print()

    # Step 6: Query Gemini 2.5 Flash with the retrieved context and citation constraint.
    print("=== 6. Grounded Generation (Gemini 2.5 Flash @ temp=0.0) ===")
    answer = generate_grounded_answer(user_query, reranked_chunks)
    print(f"\nModel Output:\n{answer}\n")

    # Step 7: Perform regex citation verification against the passed chunks.
    print("=== 7. Citation Audit Verification ===")
    audit_report = audit_citations(answer, reranked_chunks)
    print(f"Audit Result: {audit_report['status']}")
    print(f"Valid Citations: {audit_report['verified_citations']}")
    print(f"Hallucinated Citations: {audit_report['hallucinated_citations']}")


# Ensures the script only runs when executed directly from the terminal.
if __name__ == "__main__":
    main()