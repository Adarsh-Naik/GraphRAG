import os
from typing import List
import fitz  # PyMuPDF
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic_settings import BaseSettings
from pydantic import BaseModel
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
import uuid
import time
from langchain_core.messages import SystemMessage, HumanMessage

from fastapi.middleware.cors import CORSMiddleware
import concurrent.futures

# Utility batching helper
def _batched(iterable, n):
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 1. Configuration ---
class AppSettings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687/neo4j"  # Specify database name explicitly
    neo4j_username: str = "neo4j"
    neo4j_password: str = "neo4j@123"  # Change in production!
    ollama_model: str = "gpt-oss:20b" # LLM name here
    embedding_model: str = "all-minilm:latest" # Embedding model here
    ollama_base_url: str = "Ollama URL Here"
    # Ingestion performance tuning
    chunk_size: int = 1024
    chunk_overlap: int = 100
    graph_extract_batch_size: int = 8
    graph_extract_max_workers: int = 4
    embedding_batch_size: int = 64

# --- 2. Initialization ---
settings = AppSettings()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Initialize Neo4jGraph
graph = Neo4jGraph(
    url=settings.neo4j_uri,
    username=settings.neo4j_username,
    password=settings.neo4j_password,
    database="neo4j"  # Explicitly set database name
)

# Create vector index with retries
def create_vector_index():
    max_retries = 3
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            graph.query("""
            CREATE VECTOR INDEX source_embeddings IF NOT EXISTS
            FOR (s:Source) ON (s.embedding)
            OPTIONS { indexConfig: { `vector.dimensions`: 384, `vector.similarity_function`: 'cosine' } }
            """)
            logger.info("Vector index 'source_embeddings' created or already exists.")
            
            # Verify index creation
            index_check = graph.query("SHOW INDEXES YIELD name WHERE name = 'source_embeddings' RETURN count(*) AS count")
            if index_check[0]["count"] > 0:
                logger.info("Confirmed 'source_embeddings' index exists.")
                return
            else:
                logger.warning(f"Index creation attempt {attempt + 1} failed: Index not found after creation.")
        except Exception as e:
            logger.error(f"Index creation attempt {attempt + 1} failed: {e}")
        if attempt < max_retries - 1:
            logger.info(f"Retrying index creation in {retry_delay} seconds...")
            time.sleep(retry_delay)
    raise Exception("Failed to create or verify 'source_embeddings' index after retries.")

# Initialize LLM and Embeddings
llm = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
embeddings = OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
llm_transformer = LLMGraphTransformer(llm=llm)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

def _extract_graph_documents_batched(docs: List[Document]) -> List:
    """Parallelize LLM-based graph extraction across batches to reduce wall time."""
    if not docs:
        return []
    batch_size = max(1, settings.graph_extract_batch_size)
    max_workers = max(1, settings.graph_extract_max_workers)
    logger.info(f"[INGEST] Graph extraction with batch_size={batch_size}, max_workers={max_workers}")
    results: List = []
    t_start = time.time()
    # Submit each batch as a separate task
    batches = list(_batched(docs, batch_size))
    logger.info(f"[INGEST] Total {len(batches)} batches for {len(docs)} chunks")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(llm_transformer.convert_to_graph_documents, batch): idx
            for idx, batch in enumerate(batches)
        }
        # Collect in original batch order to keep determinism
        collected = {}
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                batch_graph_docs = future.result()
                collected[idx] = batch_graph_docs
                logger.info(f"[INGEST] Graph batch {idx+1}/{len(batches)} extracted ({sum(len(gd.nodes) for gd in batch_graph_docs)} nodes, {sum(len(gd.relationships) for gd in batch_graph_docs)} rels)")
            except Exception as e:
                logger.error(f"[INGEST] Graph extraction failed for batch {idx}: {e}")
                collected[idx] = []
        for i in range(len(batches)):
            results.extend(collected.get(i, []))
    logger.info(f"[INGEST] Graph extraction completed in {round(time.time()-t_start,3)}s")
    return results

def _embed_documents_batched(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    batch_size = max(1, settings.embedding_batch_size)
    all_embeddings: List[List[float]] = []
    for batch in _batched(texts, batch_size):
        t0 = time.time()
        embs = embeddings.embed_documents(batch)
        all_embeddings.extend(embs)
        logger.info(f"[INGEST] Embedded batch size={len(batch)} in {round(time.time()-t0,3)}s")
    return all_embeddings

# --- 3. Ingestion Endpoint ---
@app.post("/v1/process-pdfs", summary="Parse, chunk, extract, and store PDFs into Neo4j with embeddings")
async def process_pdfs_endpoint(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    processed_files = []
    
    for uploaded_file in files:
        if uploaded_file.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail=f"File '{uploaded_file.filename}' is not a PDF.")

        try:
            start_total = time.time()
            logger.info(f"[INGEST] Start processing file: {uploaded_file.filename} ({uploaded_file.size if hasattr(uploaded_file, 'size') else 'unknown'} bytes)")

            t0 = time.time()
            pdf_bytes = await uploaded_file.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            num_pages = doc.page_count if hasattr(doc, 'page_count') else len(doc)
            logger.info(f"[INGEST] Opened PDF '{uploaded_file.filename}' with {num_pages} pages in {round(time.time()-t0,3)}s")

            t1 = time.time()
            full_text = "".join(page.get_text() for page in doc)
            doc.close()
            text_len = len(full_text)
            logger.info(f"[INGEST] Extracted text length={text_len} chars in {round(time.time()-t1,3)}s")
            
            if not full_text.strip():
                processed_files.append({"filename": uploaded_file.filename, "status": "skipped_no_text"})
                logger.warning(f"[INGEST] Skipped '{uploaded_file.filename}' due to empty text. Total time {round(time.time()-start_total,3)}s")
                continue

            # Create chunks
            t2 = time.time()
            langchain_documents = text_splitter.create_documents(
                [full_text],
                metadatas=[{"filename": uploaded_file.filename}]
            )
            logger.info(f"[INGEST] Created {len(langchain_documents)} chunks in {round(time.time()-t2,3)}s (avg chunk len ~{round(sum(len(d.page_content) for d in langchain_documents)/max(len(langchain_documents),1))} chars)")

            # Add unique doc_id
            for i, doc in enumerate(langchain_documents):
                doc.metadata["doc_id"] = f"{uploaded_file.filename}_{uuid.uuid4()}"
            logger.info(f"[INGEST] Assigned doc_ids to chunks for '{uploaded_file.filename}'")

            # Extract Nodes & Relationships (batched + parallel)
            t3 = time.time()
            graph_documents = _extract_graph_documents_batched(langchain_documents)
            logger.info(f"[INGEST] Graph transform produced {sum(len(gd.nodes) for gd in graph_documents)} nodes and {sum(len(gd.relationships) for gd in graph_documents)} relationships across {len(graph_documents)} graph docs in {round(time.time()-t3,3)}s")
            
            # Store Graph Structure
            t4 = time.time()
            graph.add_graph_documents(
                graph_documents,
                baseEntityLabel=True,
                include_source=True
            )
            logger.info(f"[INGEST] Stored graph structure in {round(time.time()-t4,3)}s")

            # Generate and Store Embeddings (batched)
            t5 = time.time()
            doc_texts = [doc.page_content for doc in langchain_documents]
            doc_embeddings = _embed_documents_batched(doc_texts)
            emb_dim = len(doc_embeddings[0]) if doc_embeddings else 0
            logger.info(f"[INGEST] Generated {len(doc_embeddings)} embeddings (dim={emb_dim}) in {round(time.time()-t5,3)}s")

            # Store embeddings and metadata
            t6 = time.time()
            update_query = """
            UNWIND $data AS row
            MERGE (s:Source {doc_id: row.doc_id})
            SET s.text = row.text,
                s.embedding = row.embedding,
                s.filename = row.filename
            """
            data_to_update = [
                {
                    "doc_id": doc.metadata["doc_id"],
                    "text": doc.page_content,
                    "embedding": emb,
                    "filename": uploaded_file.filename
                }
                for doc, emb in zip(langchain_documents, doc_embeddings)
            ]
            graph.query(update_query, params={'data': data_to_update})
            logger.info(f"[INGEST] Stored {len(data_to_update)} Source nodes with embeddings in {round(time.time()-t6,3)}s")

            # Verify Source nodes
            t7 = time.time()
            verify_query = """
            MATCH (s:Source)
            WHERE s.filename = $filename AND s.embedding IS NOT NULL
            RETURN count(s) AS count, collect(s.doc_id) AS doc_ids
            """
            result = graph.query(verify_query, params={'filename': uploaded_file.filename})
            logger.info(f"[INGEST] Verified {result[0]['count']} embedded Source nodes for '{uploaded_file.filename}' in {round(time.time()-t7,3)}s")

            processed_files.append({"filename": uploaded_file.filename, "status": "success"})
            logger.info(f"[INGEST] Completed processing for '{uploaded_file.filename}' in {round(time.time()-start_total,3)}s")

        except Exception as e:
            error_detail = f"Failed to process file {uploaded_file.filename}: {e}"
            logger.error(error_detail)
            processed_files.append({"filename": uploaded_file.filename, "status": "error", "detail": str(e)})

    return {
        "message": "File processing complete.",
        "results": processed_files
    }

# --- 4. Search Request Model ---
class HybridSearchRequest(BaseModel):
    query: str
    top_k: int = 8

# --- 5. Hybrid Search Endpoint ---
@app.post("/v1/hybrid-search", summary="Perform hybrid vector + graph search for RAG context")
async def hybrid_search_endpoint(request: HybridSearchRequest):
    try:
        # Verify index exists
        index_check = graph.query("SHOW INDEXES YIELD name WHERE name = 'source_embeddings' RETURN count(*) AS count")
        if index_check[0]["count"] == 0:
            logger.error("Vector index 'source_embeddings' does not exist. Attempting to recreate.")
            create_vector_index()

        # Stage 1: Vector Similarity Search
        query_embedding = embeddings.embed_query(request.query)
        logger.info(f"Generated query embedding for: {request.query}")

        vector_search_query = """
        CALL db.index.vector.queryNodes('source_embeddings', $top_k, $query_vector)
        YIELD node, score
        RETURN node.doc_id AS doc_id, node.text AS text, score
        """
        vector_results = graph.query(
            vector_search_query,
            params={'top_k': request.top_k, 'query_vector': query_embedding}
        )
        logger.info(f"Vector search returned {len(vector_results)} results")

        # Debug: Log raw vector results
        for res in vector_results:
            logger.info(f"Vector result: {res}")

        if not vector_results:
            # Check Source nodes and embeddings
            check_nodes = graph.query("MATCH (s:Source) RETURN count(s) AS count")
            check_embeddings = graph.query("""
            MATCH (s:Source)
            WHERE s.embedding IS NOT NULL
            RETURN count(s) AS count
            """)
            logger.info(f"Total Source nodes: {check_nodes[0]['count']}")
            logger.info(f"Source nodes with embeddings: {check_embeddings[0]['count']}")
            logger.warning("No vector search results found. Check if 'source_embeddings' index is populated and embeddings match.")
            # Even if no context, stream LLM response explaining no context
            def empty_streamer():
                sys = SystemMessage(content=(
                    "You are a helpful assistant. If no context is provided, explain that no relevant information was found."
                ))
                user = HumanMessage(content=f"User query: {request.query}\n\nContext: <none>")
                for chunk in llm.stream([sys, user]):
                    if chunk.content:
                        yield f"data: {chunk.content}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(empty_streamer(), media_type="text/event-stream", headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            })

        # Extract vector hits
        vector_hits = [
            {"doc_id": res["doc_id"] if res["doc_id"] else "unknown", "text": res["text"], "score": res["score"]}
            for res in vector_results if res["text"]
        ]
        # Print vector context that will be used
        try:
            vh_debug = []
            for vh in vector_hits:
                snippet = (vh.get("text") or "").replace("\n", " ")
                snippet = (snippet[:200] + "…") if len(snippet) > 200 else snippet
                vh_debug.append(f"doc_id={vh.get('doc_id','')} score={round(float(vh.get('score',0.0)),3)} snippet=\"{snippet}\"")
            logger.info("Vector hits context (post-processed):\n" + "\n".join(vh_debug))
        except Exception as _e:
            logger.warning(f"Failed to log vector hits context: {_e}")

        # Stage 2: Graph Context Expansion
        source_node_ids = [res["doc_id"] for res in vector_results if res["doc_id"]]
        logger.info(f"Source node IDs for graph traversal: {source_node_ids}")

        graph_traversal_query = """
        MATCH (s:Source)
        WHERE s.doc_id IN $source_ids
        MATCH (s)-[*1..3]-(n)
        WITH s, collect(DISTINCT n) AS neighbors
        RETURN s.doc_id AS source_id,
               [n IN neighbors | {
                   doc_id: coalesce(n.doc_id, ''),
                   labels: labels(n),
                   name: coalesce(n.name, n.title, ''),
                   filename: coalesce(n.filename, ''),
                   text: CASE WHEN n.text IS NOT NULL THEN left(n.text, 200) ELSE '' END
               }] AS neighbor_nodes
        """
        graph_results = graph.query(
            graph_traversal_query,
            params={'source_ids': source_node_ids}
        )
        logger.info(f"Graph traversal returned {len(graph_results)} neighbor sets")

        # Format graph context
        graph_context = []
        total_neighbors = 0
        for record in graph_results:
            source_id = record.get("source_id", "unknown")
            neighbors = record.get("neighbor_nodes", []) or []
            total_neighbors += len(neighbors)
            for n in neighbors:
                labels = ":".join(n.get("labels", []))
                name_or_snippet = n.get("name") or (n.get("text") or "").strip()
                name_or_snippet = (name_or_snippet[:200] + "…") if name_or_snippet and len(name_or_snippet) > 200 else name_or_snippet
                doc_id = n.get("doc_id") or ""
                filename = n.get("filename") or ""
                entry = f"{source_id} -> [{labels}] {name_or_snippet} (doc_id={doc_id}{', file='+filename if filename else ''})"
                graph_context.append(entry)

        # Fallback: if no neighbors were found via relationships, surface sibling chunks by filename
        if total_neighbors == 0:
            logger.info("No neighbors via relationships; using filename-based sibling fallback.")
            fallback_query = """
            MATCH (s:Source)
            WHERE s.doc_id IN $source_ids
            WITH s
            MATCH (o:Source)
            WHERE o.filename = s.filename AND o.doc_id <> s.doc_id
            WITH s, collect(o)[..10] AS siblings  // limit per source to avoid bloat
            RETURN s.doc_id AS source_id,
                   [o IN siblings | {
                       doc_id: coalesce(o.doc_id, ''),
                       labels: labels(o),
                       filename: coalesce(o.filename, ''),
                       text: CASE WHEN o.text IS NOT NULL THEN left(o.text, 200) ELSE '' END
                   }] AS neighbor_nodes
            """
            fallback_results = graph.query(
                fallback_query,
                params={'source_ids': source_node_ids}
            )
            for record in fallback_results:
                source_id = record.get("source_id", "unknown")
                neighbors = record.get("neighbor_nodes", []) or []
                for n in neighbors:
                    labels = ":".join(n.get("labels", []))
                    snippet = (n.get("text") or "").strip()
                    snippet = (snippet[:200] + "…") if snippet and len(snippet) > 200 else snippet
                    doc_id = n.get("doc_id") or ""
                    filename = n.get("filename") or ""
                    entry = f"{source_id} -> [{labels}] {snippet} (doc_id={doc_id}{', file='+filename if filename else ''})"
                    graph_context.append(entry)

        # Print graph context that will be used
        try:
            if graph_context:
                logger.info("Graph context (post-processed):\n" + "\n".join(graph_context))
            else:
                logger.info("Graph context (post-processed): <empty>")
        except Exception as _e:
            logger.warning(f"Failed to log graph context: {_e}")

        # Build prompt template
        def truncate_text(text: str, max_len: int = 600) -> str:
            if not text:
                return ""
            return text if len(text) <= max_len else text[:max_len] + "…"

        top_hits = vector_hits[: min(len(vector_hits), 5)]
        hits_str_parts = []
        for i, h in enumerate(top_hits, start=1):
            snippet = truncate_text(h.get("text") or "", 400)
            hits_str_parts.append(f"[{i}] score={round(float(h.get('score', 0.0)), 3)} doc_id={h.get('doc_id','')}\n{snippet}")
        hits_str = "\n\n".join(hits_str_parts)
        graph_str = "\n".join(graph_context[:50]) if graph_context else ""

        system_prompt = (
            "You are a precise and concise assistant. Use ONLY the provided context to answer the user's query. "
            "If the context is insufficient, say so and ask for clarification. Keep answers short (<= 6 sentences)."
        )
        user_prompt = (
            f"User query:\n{request.query}\n\n"
            f"Vector hits (summarized):\n{hits_str}\n\n"
            f"Graph context (edges/nodes summarized):\n{graph_str}"
        )

        def streamer():
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]
            for chunk in llm.stream(messages):
                if chunk.content:
                    yield f"data: {chunk.content}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(streamer(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        })

    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to perform search: {e}")

# --- 6. Startup Event ---
@app.on_event("startup")
async def startup_event():
    try:
        graph.query("MATCH (n) RETURN count(n) AS count")
        logger.info("Neo4j connection successful.")
    except Exception as e:
        logger.error(f"Neo4j connection failed: {e}")
        raise Exception(f"Neo4j connection failed: {e}")

    # Create and verify index at startup
    create_vector_index()
