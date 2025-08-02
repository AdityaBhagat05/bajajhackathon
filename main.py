# # # import os
# # # import io
# # # import requests
# # # from typing import List, Dict
# # # from fastapi import FastAPI, HTTPException, Header
# # # from pydantic import BaseModel
# # # from PyPDF2 import PdfReader
# # # import docx

# # # # Use the new Pinecone class
# # # from pinecone import Pinecone  
# # # import numpy as np

# # # # Use google.generativeai for Google AI Studio
# # # import google.generativeai as genai

# # # from dotenv import load_dotenv

# # # # ---------------------------
# # # # Load .env and Configuration
# # # # ---------------------------

# # # load_dotenv()

# # # PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# # # GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# # # required_vars = ["PINECONE_API_KEY", "GEMINI_API_KEY"]
# # # missing = [v for v in required_vars if not os.getenv(v)]
# # # if missing:
# # #     raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

# # # # Configure genai with your API key
# # # genai.configure(api_key=GEMINI_API_KEY)

# # # # ---------------------------
# # # # Initialize Pinecone
# # # # ---------------------------

# # # pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
# # # INDEX_NAME = "document-embeddings"

# # # # ---------------------------
# # # # FastAPI App
# # # # ---------------------------

# # # app = FastAPI(title="LLM-Powered Query-Retrieval API (GenAI + Pinecone)")

# # # class QueryRequest(BaseModel):
# # #     documents: List[str]
# # #     questions: List[str]

# # # class Answer(BaseModel):
# # #     question: str
# # #     answer: str

# # # class QueryResponse(BaseModel):
# # #     answers: List[Answer]

# # # # ---------------------------
# # # # Document Ingestion Helpers
# # # # ---------------------------

# # # def download_and_extract_text(url: str) -> str:
# # #     r = requests.get(url)
# # #     r.raise_for_status()
# # #     content_type = r.headers.get("Content-Type", "")
# # #     data = r.content

# # #     if "pdf" in content_type or url.lower().endswith(".pdf"):
# # #         reader = PdfReader(io.BytesIO(data))
# # #         return "\n".join(page.extract_text() or "" for page in reader.pages)
# # #     elif "officedocument.wordprocessingml.document" in content_type or url.lower().endswith(".docx"):
# # #         doc = docx.Document(io.BytesIO(data))
# # #         return "\n".join(p.text for p in doc.paragraphs)
# # #     else:
# # #         # Try text/plain as fallback
# # #         try:
# # #             return data.decode('utf-8')
# # #         except:
# # #             raise ValueError(f"Unsupported document type: {content_type}")

# # # # ---------------------------
# # # # Embedding via Google AI Studio
# # # # ---------------------------

# # # def embed_texts(texts: List[str]) -> np.ndarray:
# # #     """
# # #     Generate embeddings using Google AI Studio's embedding model.
# # #     Returns: numpy array shape (len(texts), embedding_dim)
# # #     """
# # #     # Using the embedding model from Google AI Studio
# # #     model = 'models/text-embedding-004'  # Latest embedding model
    
# # #     embeddings = []
# # #     for text in texts:
# # #         result = genai.embed_content(
# # #             model=model,
# # #             content=text,
# # #             task_type="retrieval_document"  # or "retrieval_query" for queries
# # #         )
# # #         embeddings.append(result['embedding'])
    
# # #     return np.array(embeddings)

# # # # ---------------------------
# # # # Semantic Search
# # # # ---------------------------

# # # def semantic_search(query_vec: np.ndarray, index, top_k: int = 3) -> List[Dict]:
# # #     results = index.query(vector=query_vec.tolist(), top_k=top_k, include_metadata=True)
# # #     return [{"clause": m.metadata.get("text_snippet"), "score": m.score} for m in results.matches]

# # # # ---------------------------
# # # # API Endpoint
# # # # ---------------------------

# # # @app.post("/api/v1/hackrx/run", response_model=QueryResponse)
# # # def run_query(req: QueryRequest, authorization: str = Header(...)) -> QueryResponse:
# # #     if not authorization.startswith("Bearer "):
# # #         raise HTTPException(status_code=401, detail="Invalid auth token")

# # #     # Ingest documents
# # #     snippets: List[str] = []
# # #     for url in req.documents:
# # #         try:
# # #             text = download_and_extract_text(url)
# # #             # Split text into chunks
# # #             for i in range(0, len(text), 2_000):
# # #                 snippet = text[i : i + 2_000].strip()
# # #                 if snippet:  # Only add non-empty snippets
# # #                     snippets.append(snippet)
# # #         except Exception as e:
# # #             print(f"Error processing document {url}: {e}")
# # #             continue

# # #     if not snippets:
# # #         raise HTTPException(status_code=400, detail="No valid text snippets extracted.")

# # #     # Embed snippets
# # #     vecs = embed_texts(snippets)
# # #     dim = vecs.shape[1]

# # #     # Create or get index
# # #     try:
# # #         index_list = pinecone_client.list_indexes()
# # #         if INDEX_NAME not in [idx.name for idx in index_list]:
# # #             pinecone_client.create_index(
# # #                 name=INDEX_NAME, 
# # #                 dimension=dim,
# # #                 metric='cosine'  # or 'euclidean', 'dotproduct'
# # #             )
# # #         pinecone_index = pinecone_client.Index(INDEX_NAME)
# # #     except Exception as e:
# # #         raise HTTPException(status_code=500, detail=f"Pinecone index error: {str(e)}")

# # #     # Upsert vectors
# # #     to_upsert = [
# # #         (str(i), vecs[i].tolist(), {"text_snippet": snippets[i][:1000]})  # Limit metadata size
# # #         for i in range(len(snippets))
# # #     ]
# # #     pinecone_index.upsert(vectors=to_upsert)

# # #     # Process questions
# # #     answers: List[Answer] = []
# # #     for q in req.questions:
# # #         # Embed query with task_type="retrieval_query"
# # #         result = genai.embed_content(
# # #             model='models/text-embedding-004',
# # #             content=q,
# # #             task_type="retrieval_query"
# # #         )
# # #         q_vec = np.array([result['embedding']])
        
# # #         matches = semantic_search(q_vec[0], pinecone_index, top_k=3)
# # #         best = matches[0] if matches else {"clause": "No relevant clause found.", "score": 0.0}
# # #         answers.append(Answer(question=q, answer=best["clause"]))

# # #     return QueryResponse(answers=answers)

# # # # ---------------------------
# # # # Optional: Health check endpoint
# # # # ---------------------------

# # # @app.get("/health")
# # # def health_check():
# # #     return {"status": "healthy"}

# # import os
# # import io
# # import requests
# # from typing import List, Dict
# # from fastapi import FastAPI, HTTPException, Header
# # from pydantic import BaseModel
# # from PyPDF2 import PdfReader
# # import docx

# # # Use the new Pinecone class
# # from pinecone import Pinecone, ServerlessSpec

# # import numpy as np

# # # Use google.generativeai for Google AI Studio
# # import google.generativeai as genai

# # from dotenv import load_dotenv

# # # ---------------------------
# # # Load .env and Configuration
# # # ---------------------------

# # load_dotenv()

# # PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# # GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# # required_vars = ["PINECONE_API_KEY", "GEMINI_API_KEY"]
# # missing = [v for v in required_vars if not os.getenv(v)]
# # if missing:
# #     raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

# # # Configure genai with your API key
# # genai.configure(api_key=GEMINI_API_KEY)

# # # ---------------------------
# # # Initialize Pinecone
# # # ---------------------------

# # pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
# # INDEX_NAME = "document-embeddings"

# # # ---------------------------
# # # FastAPI App
# # # ---------------------------

# # app = FastAPI(title="LLM-Powered Query-Retrieval API (GenAI + Pinecone)")

# # class QueryRequest(BaseModel):
# #     documents: List[str]
# #     questions: List[str]

# # class Answer(BaseModel):
# #     question: str
# #     answer: str

# # class QueryResponse(BaseModel):
# #     answers: List[Answer]

# # # ---------------------------
# # # Document Ingestion Helpers
# # # ---------------------------

# # def download_and_extract_text(url: str) -> str:
# #     r = requests.get(url)
# #     r.raise_for_status()
# #     content_type = r.headers.get("Content-Type", "")
# #     data = r.content

# #     if "pdf" in content_type or url.lower().endswith(".pdf"):
# #         reader = PdfReader(io.BytesIO(data))
# #         return "\n".join(page.extract_text() or "" for page in reader.pages)
# #     elif "officedocument.wordprocessingml.document" in content_type or url.lower().endswith(".docx"):
# #         doc = docx.Document(io.BytesIO(data))
# #         return "\n".join(p.text for p in doc.paragraphs)
# #     else:
# #         # Try text/plain as fallback
# #         try:
# #             return data.decode('utf-8')
# #         except:
# #             raise ValueError(f"Unsupported document type: {content_type}")

# # # ---------------------------
# # # Embedding via Google AI Studio
# # # ---------------------------

# # def embed_texts(texts: List[str]) -> np.ndarray:
# #     """
# #     Generate embeddings using Google AI Studio's embedding model.
# #     Returns: numpy array shape (len(texts), embedding_dim)
# #     """
# #     # Using the embedding model from Google AI Studio
# #     model = 'models/text-embedding-004'  # Latest embedding model
    
# #     embeddings = []
# #     for text in texts:
# #         result = genai.embed_content(
# #             model=model,
# #             content=text,
# #             task_type="retrieval_document"  # or "retrieval_query" for queries
# #         )
# #         embeddings.append(result['embedding'])
    
# #     return np.array(embeddings)

# # # ---------------------------
# # # Semantic Search
# # # ---------------------------

# # def semantic_search(query_vec: np.ndarray, index, top_k: int = 3) -> List[Dict]:
# #     results = index.query(vector=query_vec.tolist(), top_k=top_k, include_metadata=True)
# #     return [{"clause": m.metadata.get("text_snippet"), "score": m.score} for m in results.matches]

# # # ---------------------------
# # # API Endpoint
# # # ---------------------------

# # @app.post("/api/v1/hackrx/run", response_model=QueryResponse)
# # def run_query(req: QueryRequest, authorization: str = Header(...)) -> QueryResponse:
# #     print(f"Received request with {len(req.documents)} documents and {len(req.questions)} questions")
    
# #     if not authorization.startswith("Bearer "):
# #         raise HTTPException(status_code=401, detail="Invalid auth token")

# #     # Ingest documents
# #     snippets: List[str] = []
# #     for url in req.documents:
# #         try:
# #             print(f"Processing document: {url}")
# #             text = download_and_extract_text(url)
# #             # Split text into chunks
# #             for i in range(0, len(text), 2_000):
# #                 snippet = text[i : i + 2_000].strip()
# #                 if snippet:  # Only add non-empty snippets
# #                     snippets.append(snippet)
# #         except Exception as e:
# #             print(f"Error processing document {url}: {e}")
# #             continue

# #     if not snippets:
# #         raise HTTPException(status_code=400, detail="No valid text snippets extracted.")

# #     print(f"Extracted {len(snippets)} text snippets")

# #     # Embed snippets
# #     print("Generating embeddings...")
# #     vecs = embed_texts(snippets)
# #     dim = vecs.shape[1]
# #     print(f"Generated embeddings with dimension: {dim}")

# #     # Create or get index
# #     try:
# #         index_list = pinecone_client.list_indexes()
# #         existing_indexes = [idx.name for idx in index_list]
        
# #         if INDEX_NAME not in existing_indexes:
# #             print(f"Creating new Pinecone index: {INDEX_NAME}")
# #             pinecone_client.create_index(
# #                 name=INDEX_NAME,
# #                 dimension=dim,
# #                 metric='cosine',  # or 'euclidean', 'dotproduct'
# #                 spec=ServerlessSpec(
# #                     cloud='aws',  # or 'gcp', 'azure'
# #                     region='us-east-1'  # choose appropriate region
# #                 )
# #             )
# #         else:
# #             print(f"Using existing index: {INDEX_NAME}")
            
# #         pinecone_index = pinecone_client.Index(INDEX_NAME)
# #     except Exception as e:
# #         print(f"Pinecone index error: {str(e)}")
# #         raise HTTPException(status_code=500, detail=f"Pinecone index error: {str(e)}")

# #     # Upsert vectors
# #     print("Uploading vectors to Pinecone...")
# #     to_upsert = [
# #         (str(i), vecs[i].tolist(), {"text_snippet": snippets[i][:1000]})  # Limit metadata size
# #         for i in range(len(snippets))
# #     ]
# #     pinecone_index.upsert(vectors=to_upsert)

# #     # Process questions
# #     print("Processing questions...")
# #     answers: List[Answer] = []
# #     for q in req.questions:
# #         print(f"Processing question: {q}")
# #         # Embed query with task_type="retrieval_query"
# #         result = genai.embed_content(
# #             model='models/text-embedding-004',
# #             content=q,
# #             task_type="retrieval_query"
# #         )
# #         q_vec = np.array([result['embedding']])
        
# #         matches = semantic_search(q_vec[0], pinecone_index, top_k=3)
# #         best = matches[0] if matches else {"clause": "No relevant clause found.", "score": 0.0}
# #         answers.append(Answer(question=q, answer=best["clause"]))

# #     print("Request completed successfully")
# #     return QueryResponse(answers=answers)

# # # ---------------------------
# # # Optional: Health check endpoint
# # # ---------------------------

# # @app.get("/health")
# # def health_check():
# #     return {"status": "healthy"}

# import os
# import io
# import requests
# from typing import List, Dict, Tuple
# from fastapi import FastAPI, HTTPException, Header
# from pydantic import BaseModel
# from PyPDF2 import PdfReader
# import docx
# import re
# import time

# # Use the new Pinecone class
# from pinecone import Pinecone, ServerlessSpec
# import numpy as np

# # Use google.generativeai for Google AI Studio
# import google.generativeai as genai

# from dotenv import load_dotenv

# # ---------------------------
# # Load .env and Configuration
# # ---------------------------

# load_dotenv()

# PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# required_vars = ["PINECONE_API_KEY", "GEMINI_API_KEY"]
# missing = [v for v in required_vars if not os.getenv(v)]
# if missing:
#     raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

# # Configure genai with your API key
# genai.configure(api_key=GEMINI_API_KEY)

# # ---------------------------
# # Initialize Pinecone
# # ---------------------------

# pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
# INDEX_NAME = "document-embeddings"

# # ---------------------------
# # FastAPI App
# # ---------------------------

# app = FastAPI(title="LLM-Powered Query-Retrieval API (GenAI + Pinecone)")

# class QueryRequest(BaseModel):
#     documents: List[str]
#     questions: List[str]

# class Answer(BaseModel):
#     question: str
#     answer: str

# class QueryResponse(BaseModel):
#     answers: List[Answer]

# # ---------------------------
# # Document Ingestion Helpers
# # ---------------------------

# def download_and_extract_text(url: str) -> str:
#     """Download and extract text from a document URL."""
#     r = requests.get(url, timeout=30)
#     r.raise_for_status()
#     content_type = r.headers.get("Content-Type", "")
#     data = r.content

#     if "pdf" in content_type or url.lower().endswith(".pdf"):
#         reader = PdfReader(io.BytesIO(data))
#         pages_text = []
#         for page in reader.pages:
#             text = page.extract_text() or ""
#             pages_text.append(text)
#         return "\n".join(pages_text)
#     elif "officedocument.wordprocessingml.document" in content_type or url.lower().endswith(".docx"):
#         doc = docx.Document(io.BytesIO(data))
#         return "\n".join(p.text for p in doc.paragraphs)
#     else:
#         # Try text/plain as fallback
#         try:
#             return data.decode('utf-8')
#         except:
#             raise ValueError(f"Unsupported document type: {content_type}")

# def create_chunks_with_overlap(text: str, chunk_size: int = 3000, overlap: int = 500) -> List[str]:
#     """Create text chunks with overlap to preserve context."""
#     chunks = []
#     # Clean the text
#     text = re.sub(r'\s+', ' ', text).strip()
    
#     # Split into sentences to avoid cutting mid-sentence
#     sentences = re.split(r'(?<=[.!?])\s+', text)
    
#     current_chunk = ""
#     for sentence in sentences:
#         if len(current_chunk) + len(sentence) <= chunk_size:
#             current_chunk += sentence + " "
#         else:
#             if current_chunk:
#                 chunks.append(current_chunk.strip())
#             # Start new chunk with overlap from previous chunk
#             if len(chunks) > 0 and overlap > 0:
#                 # Take last part of previous chunk as overlap
#                 words = chunks[-1].split()
#                 overlap_words = words[-overlap//10:] if len(words) > overlap//10 else words
#                 current_chunk = " ".join(overlap_words) + " " + sentence + " "
#             else:
#                 current_chunk = sentence + " "
    
#     if current_chunk:
#         chunks.append(current_chunk.strip())
    
#     return chunks

# # ---------------------------
# # Embedding via Google AI Studio
# # ---------------------------

# def embed_texts(texts: List[str], task_type: str = "retrieval_document") -> np.ndarray:
#     """
#     Generate embeddings using Google AI Studio's embedding model.
#     Returns: numpy array shape (len(texts), embedding_dim)
#     """
#     model = 'models/text-embedding-004'
    
#     embeddings = []
#     for i, text in enumerate(texts):
#         try:
#             # Add delay to avoid rate limiting
#             if i > 0 and i % 10 == 0:
#                 time.sleep(1)
            
#             result = genai.embed_content(
#                 model=model,
#                 content=text[:8000],  # Limit text length
#                 task_type=task_type
#             )
#             embeddings.append(result['embedding'])
#         except Exception as e:
#             print(f"Error embedding text {i}: {e}")
#             # Use zero vector as fallback
#             if embeddings:
#                 embeddings.append([0] * len(embeddings[0]))
#             else:
#                 raise e
    
#     return np.array(embeddings)

# # ---------------------------
# # Semantic Search with Re-ranking
# # ---------------------------

# def semantic_search(query_vec: np.ndarray, index, top_k: int = 5) -> List[Dict]:
#     """Perform semantic search and return top results."""
#     results = index.query(
#         vector=query_vec.tolist(), 
#         top_k=top_k, 
#         include_metadata=True
#     )
#     return [
#         {
#             "clause": m.metadata.get("text_snippet", ""), 
#             "score": m.score,
#             "chunk_id": m.id
#         } 
#         for m in results.matches
#     ]

# def extract_answer_from_context(question: str, contexts: List[str]) -> str:
#     """Use Gemini to extract specific answer from contexts."""
#     if not contexts:
#         return "No relevant information found in the document."
    
#     # Combine top contexts
#     combined_context = "\n\n".join(contexts[:3])
    
#     prompt = f"""Based on the following context from a policy document, answer the question precisely and concisely.

# Context:
# {combined_context}

# Question: {question}

# Answer: """

#     try:
#         model = genai.GenerativeModel('gemini-pro')
#         response = model.generate_content(prompt)
#         return response.text.strip()
#     except Exception as e:
#         print(f"Error generating answer: {e}")
#         # Fallback to best matching context
#         return contexts[0] if contexts else "No relevant information found."

# # ---------------------------
# # API Endpoint
# # ---------------------------

# @app.post("/api/v1/hackrx/run", response_model=QueryResponse)
# def run_query(req: QueryRequest, authorization: str = Header(...)) -> QueryResponse:
#     print(f"Received request with {len(req.documents)} documents and {len(req.questions)} questions")
    
#     if not authorization.startswith("Bearer "):
#         raise HTTPException(status_code=401, detail="Invalid auth token")

#     # Delete existing index to start fresh (optional - remove in production)
#     try:
#         existing_indexes = [idx.name for idx in pinecone_client.list_indexes()]
#         if INDEX_NAME in existing_indexes:
#             pinecone_client.delete_index(INDEX_NAME)
#             time.sleep(5)  # Wait for deletion
#     except Exception as e:
#         print(f"Error deleting index: {e}")

#     # Ingest documents
#     all_chunks: List[str] = []
#     chunk_to_doc: Dict[int, str] = {}
    
#     for doc_idx, url in enumerate(req.documents):
#         try:
#             print(f"Processing document: {url}")
#             text = download_and_extract_text(url)
#             print(f"Extracted {len(text)} characters from document")
            
#             # Create chunks with overlap
#             chunks = create_chunks_with_overlap(text, chunk_size=3000, overlap=500)
            
#             # Store mapping of chunk index to document
#             for i in range(len(chunks)):
#                 chunk_to_doc[len(all_chunks) + i] = url
            
#             all_chunks.extend(chunks)
#             print(f"Created {len(chunks)} chunks from document {doc_idx}")
            
#         except Exception as e:
#             print(f"Error processing document {url}: {e}")
#             continue

#     if not all_chunks:
#         raise HTTPException(status_code=400, detail="No valid text chunks extracted.")

#     print(f"Total chunks created: {len(all_chunks)}")

#     # Embed chunks
#     print("Generating embeddings...")
#     try:
#         vecs = embed_texts(all_chunks)
#         dim = vecs.shape[1]
#         print(f"Generated embeddings with dimension: {dim}")
#     except Exception as e:
#         print(f"Error generating embeddings: {e}")
#         raise HTTPException(status_code=500, detail=f"Embedding error: {str(e)}")

#     # Create or get index
#     try:
#         existing_indexes = [idx.name for idx in pinecone_client.list_indexes()]
        
#         if INDEX_NAME not in existing_indexes:
#             print(f"Creating new Pinecone index: {INDEX_NAME}")
#             pinecone_client.create_index(
#                 name=INDEX_NAME,
#                 dimension=dim,
#                 metric='cosine',
#                 spec=ServerlessSpec(
#                     cloud='aws',
#                     region='us-east-1'
#                 )
#             )
#             # Wait for index to be ready
#             time.sleep(10)
        
#         pinecone_index = pinecone_client.Index(INDEX_NAME)
        
#         # Wait for index to be ready
#         stats = pinecone_index.describe_index_stats()
#         print(f"Index stats before upsert: {stats}")
        
#     except Exception as e:
#         print(f"Pinecone index error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Pinecone index error: {str(e)}")

#     # Upsert vectors in batches
#     print("Uploading vectors to Pinecone...")
#     batch_size = 100
#     for i in range(0, len(all_chunks), batch_size):
#         batch_end = min(i + batch_size, len(all_chunks))
#         to_upsert = [
#             (
#                 str(j), 
#                 vecs[j].tolist(), 
#                 {
#                     "text_snippet": all_chunks[j][:1000],
#                     "full_text": all_chunks[j][:5000],  # Store more text
#                     "chunk_index": j,
#                     "doc_url": chunk_to_doc.get(j, "unknown")
#                 }
#             )
#             for j in range(i, batch_end)
#         ]
#         pinecone_index.upsert(vectors=to_upsert)
#         print(f"Uploaded batch {i//batch_size + 1}/{(len(all_chunks) + batch_size - 1)//batch_size}")
    
#     # Wait for indexing
#     time.sleep(5)
    
#     # Verify upload
#     stats = pinecone_index.describe_index_stats()
#     print(f"Index stats after upsert: {stats}")

#     # Process questions
#     print("Processing questions...")
#     answers: List[Answer] = []
    
#     for q_idx, question in enumerate(req.questions):
#         print(f"\nProcessing question {q_idx + 1}: {question}")
        
#         try:
#             # Embed query
#             result = genai.embed_content(
#                 model='models/text-embedding-004',
#                 content=question,
#                 task_type="retrieval_query"
#             )
#             q_vec = np.array(result['embedding'])
            
#             # Search for relevant chunks
#             matches = semantic_search(q_vec, pinecone_index, top_k=5)
            
#             if matches and matches[0]['score'] > 0.7:  # Threshold for relevance
#                 # Extract full text from top matches
#                 contexts = [m['clause'] for m in matches if m['clause']]
                
#                 # Use LLM to extract specific answer
#                 answer = extract_answer_from_context(question, contexts)
                
#                 # If LLM fails, use best match
#                 if "No relevant" in answer and contexts:
#                     answer = contexts[0]
#             else:
#                 answer = "No relevant clause found in the document."
            
#             print(f"Answer: {answer[:100]}...")
#             answers.append(Answer(question=question, answer=answer))
            
#         except Exception as e:
#             print(f"Error processing question '{question}': {e}")
#             answers.append(Answer(
#                 question=question, 
#                 answer="Error processing this question."
#             ))

#     print("\nRequest completed successfully")
#     return QueryResponse(answers=answers)

# # ---------------------------
# # Health check endpoint
# # ---------------------------

# @app.get("/health")
# def health_check():
#     return {"status": "healthy", "indexes": list(pinecone_client.list_indexes())}

# # ---------------------------
# # Test endpoint
# # ---------------------------

# @app.get("/test-gemini")
# def test_gemini():
#     """Test Gemini API connection."""
#     try:
#         model = genai.GenerativeModel('gemini-pro')
#         response = model.generate_content("Say 'API is working'")
#         return {"status": "success", "response": response.text}
#     except Exception as e:import os
import io
import requests
from typing import List, Dict, Tuple, Optional
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from PyPDF2 import PdfReader
import docx
import re
import time
import logging
import os
# Use the new Pinecone class
from pinecone import Pinecone, ServerlessSpec
import numpy as np

# Use google.generativeai for Google AI Studio
import google.generativeai as genai

from dotenv import load_dotenv

# ---------------------------
# Setup logging
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------
# Load .env and Configuration
# ---------------------------

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

required_vars = ["PINECONE_API_KEY", "GEMINI_API_KEY"]
missing = [v for v in required_vars if not os.getenv(v)]
if missing:
    raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

# Configure genai with your API key
genai.configure(api_key=GEMINI_API_KEY)

# ---------------------------
# Initialize Pinecone
# ---------------------------

pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
INDEX_NAME = "document-embeddings"

# ---------------------------
# FastAPI App
# ---------------------------

app = FastAPI(title="LLM-Powered Query-Retrieval API (GenAI + Pinecone)")

class QueryRequest(BaseModel):
    documents: List[str]
    questions: List[str]

class Answer(BaseModel):
    question: str
    answer: str

class QueryResponse(BaseModel):
    answers: List[Answer]

# ---------------------------
# Constants
# ---------------------------
CHUNK_SIZE = 1500  # Reduced for better context focus
OVERLAP = 200
TOP_K = 10  # Increased to capture more context
RELEVANCE_THRESHOLD = 0.3  # Lowered to capture more matches

# ---------------------------
# Document Ingestion Helpers
# ---------------------------

def download_and_extract_text(url: str) -> str:
    """Download and extract text from a document URL."""
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        content_type = r.headers.get("Content-Type", "").lower()
        data = r.content

        if "pdf" in content_type or url.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            pages_text = []
            for page in reader.pages:
                text = page.extract_text() or ""
                # Remove headers/footers
                text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
                text = re.sub(r'National Insurance Co\. Ltd\..*?Page \d+', '', text, flags=re.DOTALL)
                pages_text.append(text)
            return "\n".join(pages_text)
        elif "wordprocessingml" in content_type or url.lower().endswith(".docx"):
            doc = docx.Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs)
        else:
            try:
                return data.decode('utf-8')
            except:
                raise ValueError(f"Unsupported document type: {content_type}")
    except Exception as e:
        logger.error(f"Error processing {url}: {str(e)}")
        raise

def create_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> List[str]:
    """Create text chunks with overlap using fixed boundaries."""
    chunks = []
    # Clean the text
    text = re.sub(r'\s+', ' ', text).strip()
    
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end > len(text):
            end = len(text)
        chunk = text[start:end]
        chunks.append(chunk)
        
        # Move start position with overlap
        start = end - overlap
        if start < 0:
            start = 0
            
    return chunks

# ---------------------------
# Embedding via Google AI Studio
# ---------------------------

def embed_texts(texts: List[str], task_type: str = "retrieval_document") -> np.ndarray:
    """Generate embeddings using Google AI Studio's embedding model."""
    model = 'models/text-embedding-004'
    
    embeddings = []
    for i, text in enumerate(texts):
        try:
            # Add delay to avoid rate limiting
            if i > 0 and i % 5 == 0:
                time.sleep(0.5)
            
            result = genai.embed_content(
                model=model,
                content=text[:8000],  # Limit text length
                task_type=task_type
            )
            embeddings.append(result['embedding'])
        except Exception as e:
            logger.warning(f"Error embedding text {i}: {e}")
            # Use random vector as fallback to avoid breaking indexing
            embeddings.append(np.random.rand(768).tolist())
    
    return np.array(embeddings)

# ---------------------------
# Semantic Search
# ---------------------------

def semantic_search(query_vec: np.ndarray, index, top_k: int = TOP_K) -> List[Dict]:
    """Perform semantic search and return top results."""
    try:
        results = index.query(
            vector=query_vec.tolist(), 
            top_k=top_k, 
            include_metadata=True
        )
        return [
            {
                "text": m.metadata.get("full_text", ""), 
                "score": m.score,
                "id": m.id
            } 
            for m in results.matches
        ]
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        return []

# ---------------------------
# Answer Generation
# ---------------------------

def generate_answer(question: str, context: str) -> str:
    """Generate answer using Gemini with improved prompt."""
    if not context.strip():
        return "No relevant information found in the document."
    
    prompt = f"""You are an insurance policy expert. Using EXCLUSIVELY the provided context from a policy document, 
answer the following question precisely and concisely. If the answer cannot be found in the context, 
respond with "No relevant information found."

Context:
{context}

Question: {question}

Answer:"""

    try:
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0,
                max_output_tokens=300
            )
        )
        return response.text.strip()
    except Exception as e:
        logger.error(f"Generation error: {str(e)}")
        return "Error generating answer."

# ---------------------------
# API Endpoint
# ---------------------------

@app.post("/api/v1/hackrx/run", response_model=QueryResponse)
def run_query(req: QueryRequest, authorization: str = Header(...)) -> QueryResponse:
    logger.info(f"Received request with {len(req.documents)} documents and {len(req.questions)} questions")
    
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid auth token")

    # Initialize Pinecone index
    try:
        existing_indexes = [idx.name for idx in pinecone_client.list_indexes()]
        
        if INDEX_NAME not in existing_indexes:
            logger.info(f"Creating new Pinecone index: {INDEX_NAME}")
            pinecone_client.create_index(
                name=INDEX_NAME,
                dimension=768,  # Fixed dimension for text-embedding-004
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            # Wait for index to be ready
            time.sleep(15)
        
        pinecone_index = pinecone_client.Index(INDEX_NAME)
        logger.info(f"Index stats: {pinecone_index.describe_index_stats()}")
        
    except Exception as e:
        logger.exception("Pinecone index error")
        raise HTTPException(status_code=500, detail=f"Pinecone index error: {str(e)}")

    # Ingest documents
    all_chunks: List[str] = []
    chunk_to_doc: Dict[int, str] = {}
    
    for doc_idx, url in enumerate(req.documents):
        try:
            logger.info(f"Processing document {doc_idx+1}/{len(req.documents)}: {url}")
            text = download_and_extract_text(url)
            logger.info(f"Extracted {len(text)} characters from document")
            
            # Create chunks with overlap
            chunks = create_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
            
            # Store mapping of chunk index to document
            for i in range(len(chunks)):
                chunk_to_doc[len(all_chunks) + i] = url
            
            all_chunks.extend(chunks)
            logger.info(f"Created {len(chunks)} chunks from document")
            
        except Exception as e:
            logger.error(f"Error processing document {url}: {str(e)}")
            continue

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No valid text chunks extracted.")

    logger.info(f"Total chunks created: {len(all_chunks)}")

    # Embed chunks
    logger.info("Generating embeddings...")
    try:
        vecs = embed_texts(all_chunks)
        logger.info(f"Generated embeddings with shape: {vecs.shape}")
    except Exception as e:
        logger.exception("Embedding generation failed")
        raise HTTPException(status_code=500, detail=f"Embedding error: {str(e)}")

    # Upsert vectors in batches
    logger.info("Uploading vectors to Pinecone...")
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch_end = min(i + batch_size, len(all_chunks))
        to_upsert = [
            (
                str(j), 
                vecs[j].tolist(), 
                {
                    "text_snippet": all_chunks[j][:500],
                    "full_text": all_chunks[j],  # Store full text
                    "chunk_index": j,
                    "doc_url": chunk_to_doc.get(j, "unknown")
                }
            )
            for j in range(i, batch_end)
        ]
        try:
            pinecone_index.upsert(vectors=to_upsert)
            logger.info(f"Uploaded batch {i//batch_size + 1}/{(len(all_chunks) + batch_size - 1)//batch_size}")
        except Exception as e:
            logger.error(f"Error upserting batch: {str(e)}")

    # Wait for indexing
    time.sleep(3)
    
    # Process questions
    logger.info("Processing questions...")
    answers: List[Answer] = []
    
    for question in req.questions:
        logger.info(f"Processing question: {question}")
        answer_text = "No relevant information found."
        
        try:
            # Embed query
            result = genai.embed_content(
                model='models/text-embedding-004',
                content=question,
                task_type="retrieval_query"
            )
            q_vec = np.array(result['embedding'])
            
            # Search for relevant chunks
            matches = semantic_search(q_vec, pinecone_index, top_k=TOP_K)
            relevant_matches = [m for m in matches if m['score'] > RELEVANCE_THRESHOLD]
            
            if relevant_matches:
                # Combine top matches with scores above threshold
                context_str = "\n\n".join(
                    [f"Context snippet (score: {m['score']:.2f}):\n{m['text']}" 
                     for m in relevant_matches[:3]]  # Use top 3 matches
                )
                logger.debug(f"Using context: {context_str[:500]}...")
                
                # Generate answer using combined context
                answer_text = generate_answer(question, context_str)
            else:
                logger.info(f"No relevant matches found for question: {question}")
            
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            answer_text = "Error processing this question."
        
        answers.append(Answer(question=question, answer=answer_text))

    logger.info("Request completed successfully")
    return QueryResponse(answers=answers)

# ---------------------------
# Health check endpoint
# ---------------------------

@app.get("/health")
def health_check():
    try:
        indexes = [idx.name for idx in pinecone_client.list_indexes()]
        return {"status": "healthy", "indexes": indexes}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

# ---------------------------
# Test endpoint
# ---------------------------

@app.get("/test-gemini")
def test_gemini():
    try:
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content("Say 'API is working'")
        return {"status": "success", "response": response.text}
    except Exception as e:
        return {"status": "error", "message": str(e)}

#         return {"status": "error", "message": str(e)}

