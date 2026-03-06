import os
try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False

try:
    import openai as _openai_module
    _OPENAI_AVAILABLE = True
except ImportError:
    _openai_module = None
    _OPENAI_AVAILABLE = False

from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Lazy-loaded local embedding model (loaded once, reused for every call)
# ---------------------------------------------------------------------------
_st_model = None

def _get_st_model() -> "SentenceTransformer | None":
    """Returns a cached SentenceTransformer, loading on first call."""
    global _st_model
    if not _ST_AVAILABLE:
        return None
    if _st_model is None:
        try:
            print("[INFO] Loading sentence-transformers model (first use – may take a moment)...")
            _st_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[OK] sentence-transformers model loaded (all-MiniLM-L6-v2, 384-dim).")
        except Exception as e:
            print(f"[ERROR] Failed to load sentence-transformers model: {e}")
            return None
    return _st_model

class MemoryManager:
    """
    Manages long-term memory using ChromaDB for semantic search across all conversations.
    Embeds and stores conversation messages for retrieval based on semantic similarity.

    Embedding priority:
      1. sentence-transformers (local, free, offline) — all-MiniLM-L6-v2, 384-dim
      2. OpenAI text-embedding-3-small (cloud, paid) — fallback if ST unavailable
    """

    def __init__(self):
        """Initialize ChromaDB. Embeddings are local-first; OpenAI is optional fallback."""
        self.openai_api_key = os.getenv("OPEN_AI_API_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
        self.max_results = int(os.getenv("MAX_LONG_TERM_RESULTS", "5"))

        # Determine which embedding engine will be used
        if _ST_AVAILABLE:
            self._embed_engine = "sentence-transformers"
            print("[OK] MemoryManager: Using sentence-transformers (local, free).")
        elif _OPENAI_AVAILABLE and self.openai_api_key:
            self._embed_engine = "openai"
            _openai_module.api_key = self.openai_api_key
            print("[OK] MemoryManager: Using OpenAI embeddings (cloud fallback).")
        else:
            self._embed_engine = None
            print("[WARNING] No embedding engine available. Install sentence-transformers or set OPEN_AI_API_KEY.")
            self.client = None
            self.collection = None
            return

        # Initialize ChromaDB
        db_path = os.getenv("CHROMADB_PATH", "./vector_db")
        if chromadb is None:
            print("[WARNING] ChromaDB module not found. Long-term memory disabled.")
            self.client = None
            self.collection = None
            return

        try:
            self.client = chromadb.PersistentClient(path=db_path)
            self.collection = self.client.get_or_create_collection(
                name="aria_conversations_v2",
                metadata={"hnsw:space": "cosine", "description": "Long-term conversation memory for Aria"}
            )
            print(f"[OK] ChromaDB initialized at {db_path}")
            print(f"[INFO] Collection contains {self.collection.count()} messages")
        except Exception as e:
            print(f"[ERROR] Failed to initialize ChromaDB: {e}")
            self.client = None
            self.collection = None
    
    def is_available(self) -> bool:
        """Check if memory manager is available."""
        return self.client is not None and self.collection is not None
    
    def _get_embedding(self, text: str) -> list:
        """Generate embedding using sentence-transformers (local) or OpenAI (fallback)."""
        if not text or not text.strip():
            print("[WARN] Empty text passed to _get_embedding")
            return None

        # --- Path 1: sentence-transformers (local, free) ---
        if self._embed_engine == "sentence-transformers":
            model = _get_st_model()
            if model:
                try:
                    return model.encode(text, normalize_embeddings=True).tolist()
                except Exception as e:
                    print(f"[ERROR] sentence-transformers embedding failed: {e}")
                    return None

        # --- Path 2: OpenAI embeddings (cloud fallback) ---
        if self._embed_engine == "openai" and _OPENAI_AVAILABLE:
            try:
                response = _openai_module.embeddings.create(
                    model=self.embedding_model,
                    input=text
                )
                return response.data[0].embedding
            except Exception as e:
                print(f"[ERROR] OpenAI embedding failed: {e}")
                return None

        return None
    
    def add_message(self, conversation_id: str, message: str, role: str, timestamp: str = None):
        """
        Add a message to the vector database.
        
        Args:
            conversation_id: UUID of the conversation
            message: The message content
            role: 'user' or 'assistant'
            timestamp: ISO timestamp (optional, defaults to now)
        """
        if not self.is_available():
            return False
        
        try:
            # Generate embedding
            embedding = self._get_embedding(message)
            if not embedding:
                return False
            
            # Create unique ID for this message
            message_id = f"{conversation_id}_{timestamp or datetime.utcnow().isoformat()}"
            
            # Prepare metadata
            metadata = {
                "conversation_id": conversation_id,
                "role": role,
                "timestamp": timestamp or datetime.utcnow().isoformat()
            }
            
            # Add to collection
            self.collection.add(
                ids=[message_id],
                embeddings=[embedding],
                documents=[message],
                metadatas=[metadata]
            )
            
            return True
        except Exception as e:
            print(f"[ERROR] Failed to add message to memory: {e}")
            return False
    
    def search_relevant_context(self, query: str, top_k: int = None, exclude_conversation: str = None) -> list:
        """
        Search for semantically similar messages across all conversations.
        
        Args:
            query: The search query
            top_k: Number of results to return (defaults to self.max_results)
            exclude_conversation: Optional conversation ID to exclude from results
        
        Returns:
            List of dicts: [{"text": str, "conversation_id": str, "role": str, "timestamp": str, "similarity": float}]
        """
        if not self.is_available():
            return []
        
        try:
            # Generate query embedding
            query_embedding = self._get_embedding(query)
            if not query_embedding:
                return []
            
            # Search in collection
            k = top_k or self.max_results
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k * 2  # Get extra results for filtering
            )
            
            # Process results
            relevant_messages = []
            
            if results and results['documents'] and len(results['documents']) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i]
                    distance = results['distances'][0][i]
                    
                    # Convert distance to similarity (cosine similarity = 1 - distance)
                    similarity = 1 - distance
                    
                    # Filter by threshold and exclude current conversation
                    if similarity >= self.similarity_threshold:
                        if exclude_conversation and metadata.get('conversation_id') == exclude_conversation:
                            continue
                        
                        relevant_messages.append({
                            "text": doc,
                            "conversation_id": metadata.get("conversation_id"),
                            "role": metadata.get("role"),
                            "timestamp": metadata.get("timestamp"),
                            "similarity": round(similarity, 3)
                        })
                    
                    # Stop if we have enough results
                    if len(relevant_messages) >= k:
                        break
            
            return relevant_messages
        except Exception as e:
            print(f"[ERROR] Failed to search memory: {e}")
            return []
    
    def get_stats(self) -> dict:
        """Get statistics about the memory database."""
        if not self.is_available():
            return {"available": False}
        
        try:
            count = self.collection.count()
            return {
                "available": True,
                "total_messages": count,
                "embedding_model": self.embedding_model,
                "similarity_threshold": self.similarity_threshold
            }
        except Exception as e:
            print(f"[ERROR] Failed to get stats: {e}")
            return {"available": False, "error": str(e)}
    
    def clear_memory(self):
        """Clear all stored memories. USE WITH CAUTION!"""
        if not self.is_available():
            return False
        
        try:
            # Delete and recreate collection
            try:
                self.client.delete_collection("aria_conversations_v2")
            except ValueError:
                pass # Collection might not exist
                
            self.collection = self.client.create_collection(
                name="aria_conversations_v2",
                metadata={"hnsw:space": "cosine", "description": "Long-term conversation memory for Aria"}
            )
            print("[OK] Memory cleared")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to clear memory: {e}")
            return False
