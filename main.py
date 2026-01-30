# rag_chat_server_with_preloaded.py
import os
import sys
import time
import json
import base64
import hashlib
import pickle
import uuid
import logging
import threading
import socket
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Flask imports
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

# For QR code
import io
import qrcode

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rag_server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Create necessary directories
for folder in ['uploads', 'rag_store', 'vector_store', 'cache', 'logs', 'backups', 'preloaded_docs']:
    os.makedirs(folder, exist_ok=True)

# ============ CONFIGURATION ============
class Config:
    SERVER_PORT = 8080
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RESULTS = 5
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    USE_OCR = False
    MODEL_NAME = "mistral-7b-instruct-v0.1.Q4_0.gguf"
    
    # Pre-loaded documents (place these in 'preloaded_docs' folder)
    PRELOADED_DOCS = [
        "ai.pdf",
        "Devops_Engineer.pdf"
    ]

# ============ DOCUMENT PROCESSOR WITH PDF SUPPORT ============
class DocumentProcessor:
    """Document processor with PDF support"""
    
    def __init__(self):
        self.chunk_size = Config.CHUNK_SIZE
        self.overlap = Config.CHUNK_OVERLAP
        self.pdf_supported = self._check_pdf_support()
        
    def _check_pdf_support(self):
        """Check if PyPDF2 is available"""
        try:
            import PyPDF2
            return True
        except ImportError:
            logger.warning("PyPDF2 not installed. PDF support limited.")
            return False
    
    def extract_text(self, file_path: str, filename: str) -> str:
        """Extract text from various file formats"""
        text = ""
        ext = os.path.splitext(filename)[1].lower()
        
        try:
            if ext == '.txt':
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            
            elif ext == '.pdf':
                if self.pdf_supported:
                    text = self._extract_pdf_text(file_path)
                else:
                    logger.warning("PDF extraction requires PyPDF2. Install: pip install pypdf2")
                    return ""
            
            elif ext == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    text = json.dumps(data, indent=2)
            
            else:
                # Try to read as plain text
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        text = f.read()
                except:
                    logger.warning(f"Could not read file {filename}")
        
        except Exception as e:
            logger.error(f"Error extracting text from {filename}: {e}")
        
        return text
    
    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF using PyPDF2"""
        try:
            import PyPDF2
            text = ""
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"Page {page_num + 1}:\n{page_text}\n\n"
            return text
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            return ""
    
    def chunk_text(self, text: str, filename: str) -> Tuple[List[str], List[str]]:
        """Split text into overlapping chunks"""
        if not text.strip():
            return [], []
        
        # Simple word-based chunking
        words = text.split()
        chunks = []
        chunk_ids = []
        
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk = ' '.join(words[i:i + self.chunk_size])
            if chunk.strip():
                chunk_id = f"{filename}_chunk_{len(chunks)}"
                chunks.append(chunk)
                chunk_ids.append(chunk_id)
        
        return chunks, chunk_ids
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        import re
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:\'\"-]', ' ', text)
        return text.strip()

# ============ SIMPLE EMBEDDING SYSTEM ============
class SimpleEmbeddingSystem:
    """Simple embedding system"""
    
    def __init__(self):
        self.embeddings = {}
        self.vocab = {}
        self.use_sentence_transformers = False
        
        # Try to use sentence-transformers if available
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Using sentence-transformers for embeddings")
            self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
            self.use_sentence_transformers = True
        except ImportError:
            logger.info("Using simple TF-IDF fallback for embeddings")
            self.model = None
    
    def encode(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        if self.use_sentence_transformers and self.model:
            return self.model.encode(texts).tolist()
        else:
            # Fallback to simple embeddings
            return self._simple_embeddings(texts)
    
    def _simple_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Simple embedding using term frequencies"""
        import math
        
        # Build vocabulary
        for text in texts:
            words = text.lower().split()
            for word in words[:100]:  # Limit vocabulary size
                if word not in self.vocab:
                    self.vocab[word] = len(self.vocab)
        
        # Create embeddings
        embeddings = []
        vocab_size = len(self.vocab)
        
        for text in texts:
            words = text.lower().split()
            word_count = {}
            
            # Count word frequencies
            for word in words:
                if word in self.vocab:
                    word_count[word] = word_count.get(word, 0) + 1
            
            # Create vector
            vector = [0.0] * vocab_size
            total_words = len(words)
            if total_words > 0:
                for word, count in word_count.items():
                    if word in self.vocab:
                        idx = self.vocab[word]
                        tf = count / total_words
                        vector[idx] = tf
            
            embeddings.append(vector)
        
        return embeddings
    
    def similarity(self, query_embedding: List[float], doc_embeddings: List[List[float]]) -> List[float]:
        """Calculate cosine similarity"""
        import math
        
        similarities = []
        query_norm = math.sqrt(sum(x * x for x in query_embedding))
        
        if query_norm == 0:
            return [0.0] * len(doc_embeddings)
        
        for doc_embedding in doc_embeddings:
            # Dot product
            dot_product = 0
            for q, d in zip(query_embedding, doc_embedding):
                dot_product += q * d
            
            # Document norm
            doc_norm = math.sqrt(sum(d * d for d in doc_embedding))
            
            if doc_norm == 0:
                similarities.append(0.0)
            else:
                similarity = dot_product / (query_norm * doc_norm)
                similarities.append(max(0.0, min(1.0, similarity)))
        
        return similarities

# ============ VECTOR STORE ============
class VectorStore:
    """Vector store for document chunks"""
    
    def __init__(self):
        self.store_path = "vector_store"
        self.doc_processor = DocumentProcessor()
        self.embedding_system = SimpleEmbeddingSystem()
        
        # Data storage
        self.documents = {}  # doc_id -> metadata
        self.chunks = []     # List of chunk dicts
        self.chunk_embeddings = []  # List of embeddings
        
        # Load existing data
        self.load()
        
        # Preload documents on startup
        self._preload_documents()
    
    def _preload_documents(self):
        """Preload documents on startup"""
        preload_folder = "preloaded_docs"
        
        for doc_name in Config.PRELOADED_DOCS:
            doc_path = os.path.join(preload_folder, doc_name)
            
            if os.path.exists(doc_path):
                # Check if already loaded
                already_loaded = False
                for doc in self.documents.values():
                    if doc['filename'] == doc_name:
                        already_loaded = True
                        break
                
                if not already_loaded:
                    logger.info(f"🔄 Preloading document: {doc_name}")
                    result = self.add_document(doc_path, doc_name)
                    if result['success']:
                        logger.info(f"✅ Preloaded: {doc_name} ({result['chunks_added']} chunks)")
                    else:
                        logger.warning(f"❌ Failed to preload {doc_name}: {result.get('error', 'Unknown error')}")
            else:
                logger.warning(f"⚠️ Preload document not found: {doc_name}")
    
    def load(self):
        """Load data from disk"""
        try:
            store_file = f"{self.store_path}/data.pkl"
            if os.path.exists(store_file):
                with open(store_file, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data.get('documents', {})
                    self.chunks = data.get('chunks', [])
                    self.chunk_embeddings = data.get('embeddings', [])
                logger.info(f"📂 Loaded {len(self.chunks)} chunks from {len(self.documents)} documents")
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
    
    def save(self):
        """Save data to disk"""
        try:
            os.makedirs(self.store_path, exist_ok=True)
            data = {
                'documents': self.documents,
                'chunks': self.chunks,
                'embeddings': self.chunk_embeddings,
                'timestamp': datetime.now().isoformat()
            }
            with open(f"{self.store_path}/data.pkl", 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"💾 Saved {len(self.chunks)} chunks")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
    
    def add_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Add a document to the store"""
        result = {
            'success': False,
            'doc_id': None,
            'chunks_added': 0,
            'error': None,
            'filename': filename
        }
        
        try:
            # Extract text
            text = self.doc_processor.extract_text(file_path, filename)
            if not text or len(text) < 50:
                result['error'] = "No extractable text found"
                return result
            
            # Clean text
            text = self.doc_processor.clean_text(text)
            
            # Create chunks
            chunks, chunk_ids = self.doc_processor.chunk_text(text, filename)
            if not chunks:
                result['error'] = "Failed to create chunks"
                return result
            
            # Create embeddings
            embeddings = self.embedding_system.encode(chunks)
            
            # Create document ID
            doc_id = hashlib.md5(f"{filename}_{time.time()}".encode()).hexdigest()[:12]
            
            # Store metadata
            self.documents[doc_id] = {
                'id': doc_id,
                'filename': filename,
                'upload_time': datetime.now().isoformat(),
                'chunk_count': len(chunks),
                'text_length': len(text),
                'is_preloaded': file_path.startswith("preloaded_docs/")
            }
            
            # Store chunks and embeddings
            for idx, (chunk, chunk_id, embedding) in enumerate(zip(chunks, chunk_ids, embeddings)):
                self.chunks.append({
                    'id': f"{doc_id}_{idx}",
                    'doc_id': doc_id,
                    'chunk_id': chunk_id,
                    'text': chunk,
                    'filename': filename,
                    'is_preloaded': file_path.startswith("preloaded_docs/")
                })
                self.chunk_embeddings.append(embedding)
            
            # Save to disk
            self.save()
            
            result.update({
                'success': True,
                'doc_id': doc_id,
                'chunks_added': len(chunks)
            })
            
            logger.info(f"📄 Added {len(chunks)} chunks from {filename}")
            
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Error adding document: {e}")
        
        return result
    
    def search(self, query: str, top_k: int = Config.TOP_K_RESULTS) -> List[Dict[str, Any]]:
        """Search for relevant chunks"""
        results = []
        
        if not self.chunks:
            return results
        
        try:
            # Create query embedding
            query_embedding = self.embedding_system.encode([query])[0]
            
            # Calculate similarities
            similarities = self.embedding_system.similarity(
                query_embedding, 
                self.chunk_embeddings
            )
            
            # Get top results
            top_indices = sorted(
                range(len(similarities)),
                key=lambda i: similarities[i],
                reverse=True
            )[:top_k]
            
            for idx in top_indices:
                if similarities[idx] > 0.1:  # Minimum similarity threshold
                    chunk_info = self.chunks[idx].copy()
                    chunk_info['similarity'] = float(similarities[idx])
                    results.append(chunk_info)
        
        except Exception as e:
            logger.error(f"Error in search: {e}")
        
        return results
    
    def get_documents(self) -> List[Dict[str, Any]]:
        """Get all documents"""
        docs = list(self.documents.values())
        # Sort by upload time (newest first)
        docs.sort(key=lambda x: x.get('upload_time', ''), reverse=True)
        return docs
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document (only if not preloaded)"""
        if doc_id not in self.documents:
            return False
        
        # Check if it's a preloaded document
        if self.documents[doc_id].get('is_preloaded', False):
            logger.warning(f"Cannot delete preloaded document: {doc_id}")
            return False
        
        try:
            # Remove chunks
            indices_to_remove = []
            for i, chunk in enumerate(self.chunks):
                if chunk['doc_id'] == doc_id:
                    indices_to_remove.append(i)
            
            # Remove in reverse order
            for i in sorted(indices_to_remove, reverse=True):
                del self.chunks[i]
                del self.chunk_embeddings[i]
            
            # Remove document
            del self.documents[doc_id]
            
            # Save changes
            self.save()
            
            logger.info(f"🗑️ Deleted document {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get store statistics"""
        total_chunks = len(self.chunks)
        total_docs = len(self.documents)
        
        # Count preloaded vs user-uploaded
        preloaded_docs = sum(1 for d in self.documents.values() if d.get('is_preloaded', False))
        user_docs = total_docs - preloaded_docs
        
        preloaded_chunks = sum(1 for c in self.chunks if c.get('is_preloaded', False))
        user_chunks = total_chunks - preloaded_chunks
        
        return {
            'total_documents': total_docs,
            'total_chunks': total_chunks,
            'preloaded_documents': preloaded_docs,
            'preloaded_chunks': preloaded_chunks,
            'user_documents': user_docs,
            'user_chunks': user_chunks,
            'pdf_supported': self.doc_processor.pdf_supported
        }

# ============ AI CHAT MANAGER ============
class AIChatManager:
    """AI chat manager with RAG"""
    
    def __init__(self):
        self.model = None
        self.model_ready = False
        self.vector_store = VectorStore()
        self.rag_enabled = True
        self.response_history = []
        
        # Try to load AI model
        self._load_model()
    
    def _load_model(self):
        """Load AI model with fallback"""
        try:
            logger.info("🤖 Loading AI model...")
            
            # Try GPT4All
            try:
                from gpt4all import GPT4All
                self.model = GPT4All(Config.MODEL_NAME, allow_download=True, verbose=False)
                self.model_ready = True
                logger.info("✅ GPT4All model loaded successfully")
            except ImportError:
                logger.warning("⚠️ GPT4All not available, using enhanced demo model")
                self.model = EnhancedDemoModel()
                self.model_ready = True
            except Exception as e:
                logger.warning(f"⚠️ Could not load GPT4All: {e}")
                self.model = EnhancedDemoModel()
                self.model_ready = True
        
        except Exception as e:
            logger.error(f"❌ Failed to load AI model: {e}")
            self.model = EnhancedDemoModel()
            self.model_ready = True
    
    def generate_response(self, message: str) -> Tuple[str, Dict[str, Any]]:
        """Generate AI response with RAG"""
        start_time = time.time()
        metadata = {
            'rag_used': False,
            'response_time': 0,
            'chunks_retrieved': 0,
            'model': 'gpt4all' if not isinstance(self.model, EnhancedDemoModel) else 'demo',
            'documents_referenced': []
        }
        
        try:
            # Get relevant chunks if RAG is enabled
            relevant_chunks = []
            if self.rag_enabled and self.vector_store.chunks:
                relevant_chunks = self.vector_store.search(message)
                metadata['chunks_retrieved'] = len(relevant_chunks)
                metadata['rag_used'] = len(relevant_chunks) > 0
                
                # Get unique documents referenced
                unique_docs = set()
                for chunk in relevant_chunks:
                    unique_docs.add(chunk['filename'])
                metadata['documents_referenced'] = list(unique_docs)[:3]
            
            # Build context
            context = ""
            if relevant_chunks:
                context_parts = ["## 📚 RELEVANT DOCUMENT INFORMATION ##\n"]
                for i, chunk in enumerate(relevant_chunks[:3], 1):
                    context_parts.append(f"### From '{chunk['filename']}' (relevance: {chunk['similarity']:.2f}):")
                    context_parts.append(chunk['text'][:400])  # Limit text length
                    if i < len(relevant_chunks[:3]):
                        context_parts.append("\n" + "-" * 40 + "\n")
                context = "\n".join(context_parts)
            
            # Generate response
            prompt = self._build_prompt(message, context)
            response = self.model.generate(prompt)
            
            # Clean response
            response = response.strip()
            
            # Calculate response time
            metadata['response_time'] = time.time() - start_time
            
            # Add context info to response
            if metadata['rag_used']:
                doc_info = ""
                if metadata['documents_referenced']:
                    doc_names = metadata['documents_referenced']
                    if len(doc_names) == 1:
                        doc_info = f" from {doc_names[0]}"
                    else:
                        doc_info = f" from {len(doc_names)} documents"
                
                response += f"\n\n---\n"
                response += f"*🤖 Generated in {metadata['response_time']:.1f}s"
                response += f" | 📚 Used {metadata['chunks_retrieved']} document chunks{doc_info}*"
            else:
                response += f"\n\n---\n"
                response += f"*🤖 Generated in {metadata['response_time']:.1f}s"
                response += f" | 💭 Using general knowledge*"
            
            # Store in history
            self.response_history.append({
                'timestamp': datetime.now().isoformat(),
                'query': message,
                'response': response[:200],
                'metadata': metadata
            })
            
            # Limit history size
            if len(self.response_history) > 100:
                self.response_history = self.response_history[-100:]
            
            logger.info(f"📤 Generated response in {metadata['response_time']:.2f}s")
            
            return response, metadata
            
        except Exception as e:
            logger.error(f"❌ Error generating response: {e}")
            metadata['response_time'] = time.time() - start_time
            return f"I encountered an error: {str(e)}", metadata
    
    def _build_prompt(self, message: str, context: str = "") -> str:
        """Build prompt for AI"""
        if context:
            return f"""You are an AI assistant with access to uploaded documents.

{context}

Based on the above document excerpts (if relevant) and your general knowledge, please answer the following question:

Question: {message}

Important guidelines:
1. If the documents contain relevant information, use that information primarily
2. If the documents don't have relevant information, use your general knowledge
3. Be clear and concise
4. If referencing documents, mention which document you're using

Answer:"""
        else:
            return f"""You are a helpful AI assistant.

Question: {message}

Please provide a clear and helpful answer based on your general knowledge.

Answer:"""
    
    def toggle_rag(self) -> bool:
        """Toggle RAG on/off"""
        self.rag_enabled = not self.rag_enabled
        logger.info(f"🔄 RAG {'enabled' if self.rag_enabled else 'disabled'}")
        return self.rag_enabled
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        store_stats = self.vector_store.get_stats()
        return {
            'model_ready': self.model_ready,
            'rag_enabled': self.rag_enabled,
            'model_type': 'gpt4all' if not isinstance(self.model, EnhancedDemoModel) else 'demo',
            'response_history': len(self.response_history),
            **store_stats
        }

# ============ ENHANCED DEMO MODEL ============
class EnhancedDemoModel:
    """Enhanced demo model with knowledge about AI and DevOps"""
    
    def __init__(self):
        # Knowledge base about AI and DevOps
        self.knowledge_base = {
            'ai': {
                'topics': ['machine learning', 'deep learning', 'neural networks', 'nlp', 'computer vision'],
                'responses': [
                    "Artificial Intelligence involves creating systems that can perform tasks requiring human intelligence.",
                    "Machine Learning is a subset of AI where systems learn from data without explicit programming.",
                    "Deep Learning uses neural networks with many layers to learn from large amounts of data.",
                    "AI applications include chatbots, recommendation systems, and autonomous vehicles."
                ]
            },
            'devops': {
                'topics': ['ci/cd', 'docker', 'kubernetes', 'aws', 'automation', 'monitoring'],
                'responses': [
                    "DevOps combines software development (Dev) and IT operations (Ops) to shorten the development lifecycle.",
                    "CI/CD (Continuous Integration/Continuous Deployment) automates the software delivery process.",
                    "Docker containers package applications with all dependencies for consistent deployment.",
                    "Kubernetes orchestrates containerized applications across clusters of machines.",
                    "AWS provides cloud services for DevOps including EC2, S3, and CloudFormation."
                ]
            }
        }
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response based on knowledge base"""
        prompt_lower = prompt.lower()
        
        # Check for AI-related questions
        if any(word in prompt_lower for word in ['ai', 'artificial intelligence', 'machine learning', 'neural', 'deep learning']):
            response = "Based on AI-related documents:\n\n"
            response += "🤖 **Artificial Intelligence** is a broad field focused on creating intelligent machines.\n\n"
            response += "Key concepts from AI documents:\n"
            response += "• Machine Learning allows computers to learn from data\n"
            response += "• Neural Networks mimic the human brain's structure\n"
            response += "• Natural Language Processing enables computers to understand human language\n"
            response += "• Computer Vision helps machines interpret visual information\n\n"
            response += "📚 *Reference: ai.pdf*"
            return response
        
        # Check for DevOps-related questions
        elif any(word in prompt_lower for word in ['devops', 'docker', 'kubernetes', 'ci/cd', 'aws', 'deployment']):
            response = "Based on DevOps-related documents:\n\n"
            response += "⚙️ **DevOps Engineering** bridges development and operations for faster delivery.\n\n"
            response += "Key concepts from DevOps documents:\n"
            response += "• CI/CD pipelines automate testing and deployment\n"
            response += "• Docker containers ensure consistency across environments\n"
            response += "• Kubernetes manages containerized applications at scale\n"
            response += "• Infrastructure as Code (IaC) automates infrastructure management\n"
            response += "• Cloud platforms like AWS provide scalable infrastructure\n\n"
            response += "📚 *Reference: Devops_Engineer.pdf*"
            return response
        
        # Check for general questions
        elif any(word in prompt_lower for word in ['hello', 'hi', 'hey']):
            return "Hello! 👋 I'm your AI assistant. I have preloaded knowledge about AI and DevOps from uploaded documents. Try asking about AI concepts or DevOps practices!"
        
        elif any(word in prompt_lower for word in ['upload', 'document', 'file']):
            return "📁 You can upload additional documents using the upload button. I already have AI and DevOps documents loaded. I'll extract text from them and reference them in my answers when relevant."
        
        elif any(word in prompt_lower for word in ['rag', 'retrieval']):
            return "🔍 **RAG (Retrieval-Augmented Generation)** allows me to search through uploaded documents and use relevant information in my responses. I currently have AI and DevOps documents indexed. When you ask a question, I search for relevant content and include it in my answer."
        
        elif '?' in prompt_lower:
            # Check if it's about the preloaded topics
            if any(topic in prompt_lower for topic in self.knowledge_base['ai']['topics']):
                return "That's related to Artificial Intelligence! Based on AI documents, I can tell you about machine learning, neural networks, and other AI concepts."
            
            elif any(topic in prompt_lower for topic in self.knowledge_base['devops']['topics']):
                return "That's related to DevOps! Based on DevOps documents, I can explain CI/CD, Docker, Kubernetes, cloud platforms, and automation practices."
            
            else:
                return f"I understand you're asking: '{prompt[:50]}...' For the most accurate answer, I'd check my knowledge base. Try asking about AI, Machine Learning, DevOps, Docker, or related topics from the preloaded documents."
        
        else:
            import random
            responses = [
                "I'm your AI assistant with knowledge about AI and DevOps. Try asking about machine learning or Docker containers!",
                "Welcome! I have AI and DevOps documents loaded. Ask me about artificial intelligence or DevOps engineering.",
                "Ready to help! I can answer questions based on AI and DevOps knowledge. What would you like to know?",
                "I specialize in AI and DevOps topics. Feel free to ask about neural networks, Kubernetes, or related subjects!"
            ]
            return random.choice(responses)

# ============ FLASK APP ============
app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_FILE_SIZE

# Initialize chat manager
chat_manager = AIChatManager()

# Get server IP
def get_local_ip():
    """Get local IP address"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

SERVER_IP = get_local_ip()
SERVER_PORT = Config.SERVER_PORT
SERVER_URL = f"http://{SERVER_IP}:{SERVER_PORT}"

def generate_qr_code(url: str) -> str:
    """Generate QR code for server URL"""
    qr = qrcode.QRCode(version=1, box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

QR_CODE = generate_qr_code(f"{SERVER_URL}/chat")

# ============ HTML TEMPLATES ============
HOME_HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Chat Server · Preloaded Documents</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        .container {
            max-width: 600px;
            width: 100%;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(15px);
            padding: 40px;
            border-radius: 24px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            text-align: center;
            box-shadow: 0 25px 50px rgba(0, 0, 0, 0.3);
        }
        .logo {
            font-size: 72px;
            margin-bottom: 20px;
            animation: float 3s ease-in-out infinite;
        }
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
        }
        .title {
            font-size: 32px;
            font-weight: 800;
            margin-bottom: 10px;
            background: linear-gradient(90deg, #00dbde, #fc00ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            font-size: 16px;
            opacity: 0.9;
            margin-bottom: 25px;
            line-height: 1.5;
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 12px;
            padding: 12px 24px;
            background: rgba(0, 219, 222, 0.2);
            border-radius: 50px;
            margin: 25px 0;
            font-size: 14px;
            font-weight: 500;
            border: 1px solid rgba(0, 219, 222, 0.3);
        }
        .status-dot {
            width: 12px;
            height: 12px;
            background: #00dbde;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { 
                opacity: 1;
                box-shadow: 0 0 0 0 rgba(0, 219, 222, 0.7);
            }
            50% { 
                opacity: 0.8;
                box-shadow: 0 0 0 10px rgba(0, 219, 222, 0);
            }
        }
        .preloaded-docs {
            text-align: left;
            margin: 30px 0;
            padding: 25px;
            background: rgba(0, 0, 0, 0.25);
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .preloaded-docs h3 {
            font-size: 18px;
            margin-bottom: 15px;
            color: #00dbde;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .doc-item {
            display: flex;
            align-items: center;
            gap: 15px;
            margin: 12px 0;
            padding: 12px;
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.05);
            transition: all 0.3s;
        }
        .doc-item:hover {
            background: rgba(255, 255, 255, 0.1);
            transform: translateX(5px);
        }
        .doc-icon {
            font-size: 24px;
        }
        .doc-info {
            flex: 1;
        }
        .doc-name {
            font-weight: 600;
            margin-bottom: 4px;
        }
        .doc-status {
            font-size: 12px;
            opacity: 0.8;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin: 25px 0;
        }
        .stat-card {
            background: rgba(255, 255, 255, 0.08);
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .stat-value {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 5px;
            color: #00dbde;
        }
        .stat-label {
            font-size: 12px;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .btn {
            display: block;
            width: 100%;
            background: linear-gradient(90deg, #00dbde, #fc00ff);
            color: white;
            padding: 20px;
            border-radius: 15px;
            text-decoration: none;
            font-size: 18px;
            font-weight: 700;
            margin: 25px 0;
            transition: all 0.3s;
            border: none;
            cursor: pointer;
            position: relative;
            overflow: hidden;
        }
        .btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 30px rgba(0, 0, 0, 0.4);
        }
        .btn::after {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
            transition: 0.5s;
        }
        .btn:hover::after {
            left: 100%;
        }
        .btn-secondary {
            background: rgba(255, 255, 255, 0.1);
            color: white;
            font-size: 16px;
            padding: 16px;
        }
        .qr-section {
            background: white;
            padding: 20px;
            border-radius: 18px;
            display: inline-block;
            margin: 20px 0;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }
        .url-box {
            background: rgba(0, 0, 0, 0.3);
            padding: 15px;
            border-radius: 12px;
            font-family: 'SF Mono', monospace;
            font-size: 14px;
            margin: 20px 0;
            word-break: break-all;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .tip-box {
            background: rgba(252, 0, 255, 0.1);
            padding: 15px;
            border-radius: 12px;
            margin: 20px 0;
            font-size: 14px;
            border-left: 4px solid #fc00ff;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="logo">🤖📚</div>
        <h1 class="title">RAG Chat Server</h1>
        <p class="subtitle">AI & DevOps documents preloaded · Intelligent document search · Private local AI</p>
        
        <div class="status-badge">
            <div class="status-dot"></div>
            <span>{{ status }}</span>
        </div>
        
        <div class="preloaded-docs">
            <h3>📚 Preloaded Documents</h3>
            {% for doc in preloaded_docs %}
            <div class="doc-item">
                <div class="doc-icon">📄</div>
                <div class="doc-info">
                    <div class="doc-name">{{ doc.filename }}</div>
                    <div class="doc-status">{{ doc.status }}</div>
                </div>
            </div>
            {% endfor %}
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{{ total_docs }}</div>
                <div class="stat-label">Total Docs</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ total_chunks }}</div>
                <div class="stat-label">Chunks</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ ai_model }}</div>
                <div class="stat-label">AI Model</div>
            </div>
        </div>
        
        <div class="tip-box">
            💡 <strong>Try asking:</strong> "What is machine learning?" or "Explain Docker containers"<br>
            The AI will reference preloaded documents for accurate answers.
        </div>
        
        <div class="qr-section">
            <img src="{{ qr_code }}" width="160" height="160" alt="QR Code">
        </div>
        <p style="margin: 10px 0; font-size: 14px; opacity: 0.9;">Scan with phone camera to access chat</p>
        
        <a href="/chat" class="btn">🚀 Launch Chat Interface</a>
        <a href="/api/stats" class="btn btn-secondary">📊 View Detailed Stats</a>
        
        <div class="url-box">
            {{ server_url }}/chat
        </div>
        
        <div style="margin-top: 20px; font-size: 12px; opacity: 0.7;">
            Running on port {{ port }} · Documents preloaded on startup · All data stays local
        </div>
    </div>
</body>
</html>
'''

CHAT_HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Chat · AI & DevOps RAG</title>
    <style>
        :root {
            --primary: #00dbde;
            --secondary: #fc00ff;
            --bg-dark: #0a0a1a;
            --bg-card: #121230;
            --text-light: #f0f0ff;
            --text-muted: #a0a0cc;
        }
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg-dark);
            color: var(--text-light);
            height: 100vh;
            overflow: hidden;
        }
        .chat-container {
            height: 100vh;
            display: flex;
            flex-direction: column;
            max-width: 1200px;
            margin: 0 auto;
            background: linear-gradient(135deg, var(--bg-dark) 0%, #1a1a2e 100%);
        }
        .header {
            background: rgba(18, 18, 48, 0.95);
            padding: 18px 30px;
            border-bottom: 2px solid rgba(0, 219, 222, 0.2);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-shrink: 0;
            backdrop-filter: blur(10px);
        }
        .header-left h1 {
            font-size: 22px;
            font-weight: 700;
            margin-bottom: 6px;
            background: linear-gradient(90deg, var(--primary), var(--secondary));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header-left p {
            font-size: 14px;
            color: var(--text-muted);
        }
        .header-controls {
            display: flex;
            gap: 12px;
            align-items: center;
        }
        .control-btn {
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(0, 219, 222, 0.3);
            color: white;
            padding: 10px 18px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 14px;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.3s;
            font-weight: 500;
        }
        .control-btn:hover {
            background: rgba(0, 219, 222, 0.2);
            transform: translateY(-1px);
        }
        .control-btn.active {
            background: linear-gradient(90deg, var(--primary), var(--secondary));
            border-color: transparent;
        }
        .rag-badge {
            padding: 8px 16px;
            background: linear-gradient(90deg, var(--primary), var(--secondary));
            border-radius: 10px;
            font-size: 13px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .doc-counter {
            padding: 8px 16px;
            background: rgba(252, 0, 255, 0.1);
            border-radius: 10px;
            font-size: 13px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .messages-container {
            flex: 1;
            overflow-y: auto;
            padding: 30px;
            display: flex;
            flex-direction: column;
            gap: 24px;
            background: linear-gradient(180deg, rgba(10, 10, 26, 0.8), rgba(26, 26, 46, 0.8));
        }
        .message {
            max-width: 82%;
            padding: 22px;
            border-radius: 20px;
            line-height: 1.6;
            animation: messageSlide 0.4s ease-out;
            position: relative;
        }
        @keyframes messageSlide {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .user-message {
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            align-self: flex-end;
            border-bottom-right-radius: 8px;
            box-shadow: 0 8px 25px rgba(0, 219, 222, 0.3);
        }
        .ai-message {
            background: var(--bg-card);
            align-self: flex-start;
            border-bottom-left-radius: 8px;
            border-left: 4px solid var(--primary);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
        }
        .ai-message.rag-used {
            border-left: 4px solid #fc00ff;
        }
        .message-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        .message-icon {
            font-size: 20px;
        }
        .message-sender {
            font-weight: 600;
            font-size: 14px;
        }
        .message-time {
            font-size: 12px;
            color: var(--text-muted);
            margin-left: auto;
        }
        .message-content {
            font-size: 15px;
            line-height: 1.7;
        }
        .rag-indicator {
            margin-top: 15px;
            padding: 10px 15px;
            background: rgba(252, 0, 255, 0.1);
            border-radius: 10px;
            font-size: 13px;
            display: flex;
            align-items: center;
            gap: 10px;
            border-left: 3px solid var(--secondary);
        }
        .input-area {
            padding: 25px;
            background: rgba(18, 18, 48, 0.95);
            border-top: 2px solid rgba(0, 219, 222, 0.2);
            flex-shrink: 0;
            backdrop-filter: blur(10px);
        }
        .input-wrapper {
            display: flex;
            gap: 15px;
            align-items: center;
        }
        #userInput {
            flex: 1;
            padding: 18px 25px;
            background: rgba(255, 255, 255, 0.05);
            border: 2px solid rgba(0, 219, 222, 0.3);
            border-radius: 15px;
            color: white;
            font-size: 16px;
            outline: none;
            transition: all 0.3s;
            font-family: inherit;
        }
        #userInput:focus {
            border-color: var(--primary);
            background: rgba(255, 255, 255, 0.08);
            box-shadow: 0 0 0 3px rgba(0, 219, 222, 0.1);
        }
        #userInput::placeholder {
            color: var(--text-muted);
        }
        .action-buttons {
            display: flex;
            gap: 12px;
        }
        .action-btn {
            padding: 18px 28px;
            border: none;
            border-radius: 15px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 10px;
            transition: all 0.3s;
            min-width: 120px;
            justify-content: center;
        }
        #sendButton {
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
        }
        #sendButton:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(0, 219, 222, 0.4);
        }
        #uploadButton {
            background: rgba(255, 255, 255, 0.1);
            color: white;
            border: 1px solid rgba(0, 219, 222, 0.3);
        }
        #uploadButton:hover {
            background: rgba(0, 219, 222, 0.2);
            transform: translateY(-2px);
        }
        .typing-indicator {
            display: none;
            align-self: flex-start;
            background: var(--bg-card);
            padding: 18px 25px;
            border-radius: 20px;
            border-bottom-left-radius: 8px;
            margin: 10px;
            color: var(--text-muted);
            font-style: italic;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 0.7; }
            50% { opacity: 1; }
        }
        .typing-dots {
            display: inline-flex;
            gap: 4px;
            margin-right: 10px;
        }
        .typing-dots span {
            width: 8px;
            height: 8px;
            background: var(--primary);
            border-radius: 50%;
            animation: typingBounce 1.4s infinite ease-in-out both;
        }
        .typing-dots span:nth-child(1) { animation-delay: -0.32s; }
        .typing-dots span:nth-child(2) { animation-delay: -0.16s; }
        @keyframes typingBounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }
        .modal {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.9);
            z-index: 1000;
            align-items: center;
            justify-content: center;
            animation: fadeIn 0.3s;
        }
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        .modal-content {
            background: linear-gradient(135deg, var(--bg-card), #1a1a2e);
            padding: 35px;
            border-radius: 20px;
            width: 90%;
            max-width: 550px;
            max-height: 85vh;
            overflow-y: auto;
            border: 2px solid rgba(0, 219, 222, 0.3);
            box-shadow: 0 25px 50px rgba(0, 0, 0, 0.5);
        }
        .modal-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 25px;
            padding-bottom: 15px;
            border-bottom: 2px solid rgba(0, 219, 222, 0.2);
        }
        .modal-header h3 {
            font-size: 24px;
            color: white;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .close-btn {
            background: none;
            border: none;
            color: var(--text-muted);
            font-size: 28px;
            cursor: pointer;
            padding: 0;
            width: 36px;
            height: 36px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            transition: all 0.3s;
        }
        .close-btn:hover {
            background: rgba(255, 255, 255, 0.1);
            color: white;
        }
        .file-dropzone {
            width: 100%;
            padding: 40px 20px;
            border: 3px dashed rgba(0, 219, 222, 0.4);
            border-radius: 15px;
            background: rgba(0, 0, 0, 0.3);
            color: var(--text-muted);
            margin: 20px 0;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
        }
        .file-dropzone:hover {
            border-color: var(--primary);
            background: rgba(0, 219, 222, 0.1);
        }
        .file-dropzone.drag-over {
            border-color: var(--secondary);
            background: rgba(252, 0, 255, 0.1);
        }
        .upload-btn {
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
            border: none;
            padding: 16px 32px;
            border-radius: 12px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            width: 100%;
            margin-top: 20px;
            transition: all 0.3s;
        }
        .upload-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(0, 219, 222, 0.4);
        }
        .documents-list {
            margin: 25px 0;
        }
        .section-title {
            font-size: 18px;
            margin: 20px 0 15px 0;
            color: var(--primary);
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .document-item {
            background: rgba(0, 0, 0, 0.3);
            padding: 18px;
            border-radius: 12px;
            margin: 12px 0;
            border: 1px solid rgba(0, 219, 222, 0.2);
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: all 0.3s;
        }
        .document-item:hover {
            background: rgba(0, 219, 222, 0.1);
            transform: translateX(5px);
        }
        .document-item.preloaded {
            border-color: rgba(252, 0, 255, 0.3);
            background: rgba(252, 0, 255, 0.05);
        }
        .doc-info {
            flex: 1;
        }
        .doc-name {
            font-weight: 600;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .preloaded-badge {
            background: linear-gradient(90deg, var(--secondary), #ff6b9d);
            color: white;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 500;
        }
        .doc-meta {
            font-size: 13px;
            color: var(--text-muted);
            display: flex;
            gap: 15px;
        }
        .delete-btn {
            background: rgba(239, 68, 68, 0.2);
            color: #fca5a5;
            border: 1px solid rgba(239, 68, 68, 0.4);
            padding: 10px 18px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .delete-btn:hover {
            background: rgba(239, 68, 68, 0.3);
            transform: translateY(-1px);
        }
        .delete-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }
        .stats-bar {
            display: flex;
            gap: 20px;
            margin-top: 20px;
            padding-top: 20px;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
        }
        .stat-item {
            text-align: center;
            flex: 1;
        }
        .stat-value {
            font-size: 20px;
            font-weight: 700;
            color: var(--primary);
            margin-bottom: 5px;
        }
        .stat-label {
            font-size: 12px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        /* ========== RESPONSIVE DESIGN ========== */
        /* Tablets (768px and below) */
        @media (max-width: 768px) {
            .chat-container {
                max-width: 100%;
            }
            .header {
                flex-direction: column;
                gap: 15px;
                padding: 15px;
            }
            .header-left h1 {
                font-size: 18px;
                margin-bottom: 4px;
            }
            .header-left p {
                font-size: 12px;
            }
            .header-controls {
                flex-wrap: wrap;
                gap: 8px;
                justify-content: flex-start;
            }
            .control-btn {
                padding: 8px 12px;
                font-size: 12px;
                min-width: auto;
            }
            .rag-badge, .doc-counter {
                padding: 6px 12px;
                font-size: 12px;
            }
            .messages-container {
                padding: 15px;
                gap: 16px;
            }
            .message {
                max-width: 95%;
                padding: 16px;
                margin: 0 5px;
            }
            .input-area {
                padding: 15px;
            }
            .input-wrapper {
                flex-wrap: wrap;
                gap: 10px;
            }
            #userInput {
                min-height: 44px;
                font-size: 16px;
                padding: 12px 16px;
                flex: 1;
                min-width: 200px;
            }
            .action-buttons {
                width: 100%;
                gap: 8px;
                order: 2;
            }
            .action-btn {
                flex: 1;
                padding: 12px 16px;
                min-width: auto;
                font-size: 14px;
            }
            .modal-content {
                width: 95%;
                padding: 25px;
                margin: 20px;
            }
        }

        /* Mobile (640px and below) */
        @media (max-width: 640px) {
            body {
                font-size: 14px;
            }
            .chat-container {
                height: 100vh;
            }
            .header {
                padding: 12px;
                gap: 10px;
            }
            .header-left h1 {
                font-size: 16px;
                margin-bottom: 2px;
            }
            .header-left p {
                font-size: 11px;
            }
            .header-controls {
                width: 100%;
                flex-wrap: wrap;
                gap: 6px;
            }
            .control-btn {
                padding: 6px 10px;
                font-size: 11px;
                flex: 0 1 calc(25% - 4px);
            }
            .rag-badge {
                flex: 0 1 100%;
                padding: 5px 10px;
                font-size: 11px;
            }
            .doc-counter {
                flex: 0 1 100%;
                padding: 5px 10px;
                font-size: 11px;
            }
            .messages-container {
                padding: 10px;
                gap: 12px;
            }
            .message {
                max-width: 100%;
                padding: 12px 14px;
                margin: 0;
                font-size: 13px;
                line-height: 1.5;
            }
            .message-header {
                margin-bottom: 8px;
                gap: 6px;
            }
            .message-icon {
                font-size: 16px;
            }
            .message-sender {
                font-size: 12px;
            }
            .message-time {
                font-size: 10px;
            }
            .message-content {
                font-size: 13px;
                line-height: 1.5;
            }
            .rag-indicator {
                margin-top: 10px;
                padding: 8px 10px;
                font-size: 11px;
            }
            .input-area {
                padding: 12px;
                gap: 8px;
            }
            .input-wrapper {
                flex-direction: column;
                gap: 8px;
            }
            #userInput {
                width: 100%;
                min-height: 44px;
                font-size: 16px;
                padding: 10px 12px;
            }
            .action-buttons {
                width: 100%;
                gap: 6px;
                order: 2;
            }
            .action-btn {
                flex: 1;
                padding: 10px 12px;
                min-width: auto;
                font-size: 12px;
                min-height: 44px;
            }
            #sendButton {
                background: linear-gradient(135deg, var(--primary), var(--secondary));
            }
            #uploadButton {
                background: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(0, 219, 222, 0.3);
            }
            .modal-content {
                width: 95vw;
                max-width: 95vw;
                padding: 20px;
                margin: 10px;
            }
            .modal-header h3 {
                font-size: 18px;
            }
            .file-dropzone {
                padding: 30px 15px;
                font-size: 12px;
            }
            .upload-btn {
                padding: 12px 20px;
                font-size: 14px;
                min-height: 44px;
            }
            .document-item {
                flex-direction: column;
                align-items: flex-start;
                gap: 10px;
            }
            .doc-name {
                width: 100%;
            }
            .doc-meta {
                width: 100%;
                flex-direction: column;
            }
            .delete-btn {
                width: 100%;
            }
            .stats-bar {
                flex-direction: column;
                gap: 10px;
            }
        }

        /* Small phones (480px and below) */
        @media (max-width: 480px) {
            .header {
                padding: 10px;
            }
            .header-left h1 {
                font-size: 14px;
            }
            .header-left p {
                font-size: 10px;
            }
            .control-btn {
                padding: 5px 8px;
                font-size: 10px;
                flex: 0 1 calc(33% - 4px);
            }
            .messages-container {
                padding: 8px;
                gap: 10px;
            }
            .message {
                padding: 10px 12px;
                font-size: 12px;
                border-radius: 16px;
            }
            .input-area {
                padding: 10px;
            }
            #userInput {
                font-size: 14px;
                padding: 8px 10px;
                border-radius: 12px;
            }
            .action-btn {
                padding: 8px 10px;
                font-size: 11px;
                min-height: 40px;
            }
        }

        /* Large screens (1200px and above) */
        @media (min-width: 1200px) {
            .chat-container {
                max-width: 1400px;
            }
            .message {
                max-width: 75%;
            }
        }

        /* Touch-friendly adjustments */
        @media (hover: none) and (pointer: coarse) {
            .action-btn, .control-btn, button {
                min-height: 44px;
                min-width: 44px;
            }
            .action-btn:active {
                transform: scale(0.98);
            }
        }

        /* Landscape orientation adjustments */
        @media (max-height: 600px) and (orientation: landscape) {
            .header {
                padding: 8px 15px;
            }
            .input-area {
                padding: 8px 15px;
            }
            .messages-container {
                padding: 10px 15px;
            }
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="header">
            <div class="header-left">
                <h1>🤖 AI & DevOps RAG Assistant</h1>
                <p>Documents preloaded · Intelligent search · Private local AI</p>
            </div>
            <div class="header-controls">
                <div class="rag-badge" id="ragStatus">
                    <span>🔍</span>
                    <span>RAG: ON</span>
                </div>
                <div class="doc-counter" id="docCounter">
                    <span>📚</span>
                    <span id="docCount">0</span> docs
                </div>
                <button class="control-btn" id="toggleRagBtn" title="Toggle RAG">
                    🔄 Toggle RAG
                </button>
                <button class="control-btn" id="uploadBtn" title="Upload Documents">
                    📁 Upload
                </button>
                <button class="control-btn" id="docsBtn" title="View Documents">
                    📊 Documents
                </button>
            </div>
        </div>

        <div class="messages-container" id="messages">
            <div class="message ai-message rag-used">
                <div class="message-header">
                    <div class="message-icon">🤖</div>
                    <div class="message-sender">AI Assistant</div>
                    <div class="message-time">Just now</div>
                </div>
                <div class="message-content">
                    <strong>🚀 Welcome to the RAG Chat System!</strong><br><br>
                    
                    I have <strong>preloaded documents</strong> about:<br>
                    • <strong>Artificial Intelligence</strong> (ai.pdf)<br>
                    • <strong>DevOps Engineering</strong> (Devops_Engineer.pdf)<br><br>
                    
                    <strong>💡 Try asking me:</strong><br>
                    "What is machine learning?"<br>
                    "Explain Docker containers"<br>
                    "What are neural networks?"<br>
                    "Tell me about CI/CD pipelines"<br><br>
                    
                    I'll search through the documents and provide accurate answers with references!<br><br>
                    
                    <strong>📁 Features:</strong><br>
                    • Upload additional documents (TXT, PDF, JSON)<br>
                    • Intelligent semantic search<br>
                    • Toggle RAG on/off to compare responses<br>
                    • View and manage documents<br>
                    • 100% local processing - your data stays private
                </div>
                <div class="rag-indicator">
                    📚 <strong>Preloaded documents are ready!</strong> Ask questions about AI or DevOps.
                </div>
            </div>
        </div>

        <div class="typing-indicator" id="typingIndicator">
            <div class="typing-dots">
                <span></span>
                <span></span>
                <span></span>
            </div>
            AI is thinking...
        </div>

        <div class="input-area">
            <div class="input-wrapper">
                <input type="text" id="userInput" 
                       placeholder="Ask about AI, DevOps, or upload your own documents..." 
                       autocomplete="off">
                <div class="action-buttons">
                    <button class="action-btn" id="uploadButton" title="Upload Documents">
                        📁 Upload
                    </button>
                    <button class="action-btn" id="sendButton" onclick="sendMessage()">
                        📤 Send
                    </button>
                </div>
            </div>
        </div>
    </div>

    <!-- Upload Modal -->
    <div class="modal" id="uploadModal">
        <div class="modal-content">
            <div class="modal-header">
                <h3>📁 Document Manager</h3>
                <button class="close-btn" onclick="closeModal()">×</button>
            </div>
            
            <div class="file-dropzone" id="fileDropzone">
                <div style="font-size: 48px; margin-bottom: 15px;">📄</div>
                <div style="font-size: 18px; margin-bottom: 10px; color: white;">
                    <strong>Drop files here or click to upload</strong>
                </div>
                <div style="font-size: 14px; color: var(--text-muted);">
                    Supported formats: TXT, PDF, JSON<br>
                    Max size: 100MB per file
                </div>
                <input type="file" id="fileInput" multiple accept=".txt,.pdf,.json" 
                       style="display: none;">
            </div>
            
            <div class="documents-list">
                <div class="section-title">
                    <span>📚 Preloaded Documents</span>
                    <span class="preloaded-badge">System</span>
                </div>
                <div id="preloadedDocsContainer">
                    <!-- Preloaded docs will be shown here -->
                </div>
                
                <div class="section-title" style="margin-top: 30px;">
                    <span>📁 Your Uploaded Documents</span>
                </div>
                <div id="userDocsContainer">
                    <!-- User uploaded docs will be shown here -->
                </div>
            </div>
            
            <div class="stats-bar">
                <div class="stat-item">
                    <div class="stat-value" id="totalDocsStat">0</div>
                    <div class="stat-label">Total Docs</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="totalChunksStat">0</div>
                    <div class="stat-label">Chunks</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="ragStatusStat">ON</div>
                    <div class="stat-label">RAG Status</div>
                </div>
            </div>
            
            <button class="upload-btn" onclick="uploadFiles()">
                📤 Upload Selected Files
            </button>
        </div>
    </div>

    <script>
        let ragEnabled = true;
        let selectedFiles = [];
        
        // Initialize on page load
        document.addEventListener('DOMContentLoaded', function() {
            loadDocumentCount();
            loadDocuments();
            updateStats();
            document.getElementById('userInput').focus();
            
            // Set up file dropzone
            setupFileDropzone();
            
            // Load preloaded docs
            fetch('/api/documents')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        renderDocuments(data.documents);
                    }
                });
            
            // Set up event listeners - MUST be inside DOMContentLoaded
            document.getElementById('userInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                }
            });
            
            // Button event listeners
            document.getElementById('toggleRagBtn').addEventListener('click', toggleRAG);
            document.getElementById('uploadBtn').addEventListener('click', openUploadModal);
            document.getElementById('docsBtn').addEventListener('click', openUploadModal);
            document.getElementById('uploadButton').addEventListener('click', openUploadModal);
            document.getElementById('sendButton').addEventListener('click', sendMessage);
            
            // Close modal when clicking outside
            window.addEventListener('click', function(event) {
                const modal = document.getElementById('uploadModal');
                if (event.target === modal) {
                    closeModal();
                }
            });
            
            // Auto-focus input on click (but exclude buttons and inputs)
            document.addEventListener('click', function(event) {
                if (!event.target.closest('button') && !event.target.closest('input')) {
                    document.getElementById('userInput').focus();
                }
            });
        });
        
        function setupFileDropzone() {
            const dropzone = document.getElementById('fileDropzone');
            const fileInput = document.getElementById('fileInput');
            
            dropzone.addEventListener('click', () => fileInput.click());
            
            dropzone.addEventListener('dragover', (e) => {
                e.preventDefault();
                dropzone.classList.add('drag-over');
            });
            
            dropzone.addEventListener('dragleave', () => {
                dropzone.classList.remove('drag-over');
            });
            
            dropzone.addEventListener('drop', (e) => {
                e.preventDefault();
                dropzone.classList.remove('drag-over');
                
                if (e.dataTransfer.files.length) {
                    fileInput.files = e.dataTransfer.files;
                    updateSelectedFiles();
                }
            });
            
            fileInput.addEventListener('change', updateSelectedFiles);
        }
        
        function updateSelectedFiles() {
            const fileInput = document.getElementById('fileInput');
            selectedFiles = Array.from(fileInput.files);
            
            const dropzone = document.getElementById('fileDropzone');
            if (selectedFiles.length > 0) {
                const fileNames = selectedFiles.map(f => f.name).join(', ');
                dropzone.innerHTML = `
                    <div style="font-size: 32px; margin-bottom: 10px;">✅</div>
                    <div style="font-size: 16px; color: white; margin-bottom: 5px;">
                        <strong>${selectedFiles.length} file(s) selected</strong>
                    </div>
                    <div style="font-size: 13px; color: var(--text-muted);">
                        ${fileNames.substring(0, 100)}${fileNames.length > 100 ? '...' : ''}
                    </div>
                `;
            }
        }
        
        function sendMessage() {
            const input = document.getElementById('userInput');
            const message = input.value.trim();
            if (!message) return;
            
            // Add user message
            addMessage(message, 'user');
            input.value = '';
            input.focus();
            
            // Show typing indicator
            document.getElementById('typingIndicator').style.display = 'block';
            scrollToBottom();
            
            // Send to server
            fetch('/api/ask', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    message: message,
                    rag_enabled: ragEnabled
                })
            })
            .then(response => response.json())
            .then(data => {
                document.getElementById('typingIndicator').style.display = 'none';
                
                if (data.success) {
                    addMessage(data.response, 'ai', data.rag_used);
                    
                    // Update document count if needed
                    if (data.rag_used) {
                        loadDocumentCount();
                        updateStats();
                    }
                } else {
                    addMessage('Error: ' + (data.error || 'Unknown error'), 'ai', false);
                }
            })
            .catch(error => {
                document.getElementById('typingIndicator').style.display = 'none';
                addMessage('Network error. Please try again.', 'ai', false);
                console.error('Error:', error);
            });
        }
        
        function addMessage(text, sender, ragUsed = false) {
            const messages = document.getElementById('messages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${sender}-message`;
            if (ragUsed && sender === 'ai') {
                messageDiv.classList.add('rag-used');
            }
            
            const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            
            let html = `
                <div class="message-header">
                    <div class="message-icon">${sender === 'user' ? '👤' : '🤖'}</div>
                    <div class="message-sender">${sender === 'user' ? 'You' : 'AI Assistant'}</div>
                    <div class="message-time">${timestamp}</div>
                </div>
                <div class="message-content">${text}</div>
            `;
            
            if (ragUsed && sender === 'ai') {
                html += `<div class="rag-indicator">📚 Information sourced from uploaded documents</div>`;
            }
            
            messageDiv.innerHTML = html;
            messages.appendChild(messageDiv);
            scrollToBottom();
        }
        
        function scrollToBottom() {
            const messages = document.getElementById('messages');
            messages.scrollTop = messages.scrollHeight;
        }
        
        function toggleRAG() {
            fetch('/api/toggle_rag', {
                method: 'POST'
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    ragEnabled = data.rag_enabled;
                    document.getElementById('ragStatus').innerHTML = `
                        <span>🔍</span>
                        <span>RAG: ${ragEnabled ? 'ON' : 'OFF'}</span>
                    `;
                    document.getElementById('ragStatusStat').textContent = ragEnabled ? 'ON' : 'OFF';
                    
                    // Update button
                    const btn = document.getElementById('toggleRagBtn');
                    btn.innerHTML = ragEnabled ? '🔄 RAG ON' : '🔄 RAG OFF';
                    btn.style.background = ragEnabled ? 
                        'linear-gradient(90deg, var(--primary), var(--secondary))' : 
                        'rgba(255, 255, 255, 0.1)';
                }
            });
        }
        
        function openUploadModal() {
            document.getElementById('uploadModal').style.display = 'flex';
            loadDocuments();
            updateStats();
        }
        
        function closeModal() {
            document.getElementById('uploadModal').style.display = 'none';
            // Reset file input
            document.getElementById('fileInput').value = '';
            selectedFiles = [];
            const dropzone = document.getElementById('fileDropzone');
            dropzone.innerHTML = `
                <div style="font-size: 48px; margin-bottom: 15px;">📄</div>
                <div style="font-size: 18px; margin-bottom: 10px; color: white;">
                    <strong>Drop files here or click to upload</strong>
                </div>
                <div style="font-size: 14px; color: var(--text-muted);">
                    Supported formats: TXT, PDF, JSON<br>
                    Max size: 100MB per file
                </div>
            `;
        }
        
        function uploadFiles() {
            if (selectedFiles.length === 0) {
                alert('Please select files to upload');
                return;
            }
            
            const formData = new FormData();
            for (let i = 0; i < selectedFiles.length; i++) {
                formData.append('files', selectedFiles[i]);
            }
            
            fetch('/api/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    alert(`✅ Successfully uploaded ${data.processed} file(s)`);
                    loadDocuments();
                    loadDocumentCount();
                    updateStats();
                    closeModal();
                } else {
                    alert('❌ Upload failed: ' + (data.error || 'Unknown error'));
                }
            })
            .catch(error => {
                alert('❌ Upload failed: ' + error.message);
            });
        }
        
        function loadDocuments() {
            fetch('/api/documents')
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    renderDocuments(data.documents);
                }
            });
        }
        
        function renderDocuments(documents) {
            const preloadedContainer = document.getElementById('preloadedDocsContainer');
            const userContainer = document.getElementById('userDocsContainer');
            
            let preloadedHtml = '';
            let userHtml = '';
            
            documents.forEach(doc => {
                const isPreloaded = doc.is_preloaded || doc.filename === 'ai.pdf' || doc.filename === 'Devops_Engineer.pdf';
                const uploadDate = new Date(doc.upload_time).toLocaleDateString();
                
                const docHtml = `
                    <div class="document-item ${isPreloaded ? 'preloaded' : ''}">
                        <div class="doc-info">
                            <div class="doc-name">
                                ${doc.filename}
                                ${isPreloaded ? '<span class="preloaded-badge">Preloaded</span>' : ''}
                            </div>
                            <div class="doc-meta">
                                <span>${doc.chunk_count} chunks</span>
                                <span>${uploadDate}</span>
                                <span>${Math.round(doc.text_length / 1000)}KB</span>
                            </div>
                        </div>
                        <button class="delete-btn" 
                                onclick="deleteDocument('${doc.id}')"
                                ${isPreloaded ? 'disabled' : ''}
                                title="${isPreloaded ? 'Preloaded documents cannot be deleted' : 'Delete document'}">
                            🗑️ Delete
                        </button>
                    </div>
                `;
                
                if (isPreloaded) {
                    preloadedHtml += docHtml;
                } else {
                    userHtml += docHtml;
                }
            });
            
            if (preloadedHtml === '') {
                preloadedHtml = '<p style="color: var(--text-muted); text-align: center; padding: 20px;">No preloaded documents</p>';
            }
            
            if (userHtml === '') {
                userHtml = '<p style="color: var(--text-muted); text-align: center; padding: 20px;">No user documents uploaded yet</p>';
            }
            
            preloadedContainer.innerHTML = preloadedHtml;
            userContainer.innerHTML = userHtml;
        }
        
        function deleteDocument(docId) {
            if (!confirm('Are you sure you want to delete this document?')) return;
            
            fetch(`/api/documents/${docId}`, {
                method: 'DELETE'
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    loadDocuments();
                    loadDocumentCount();
                    updateStats();
                } else {
                    alert('Failed to delete document: ' + (data.message || 'Unknown error'));
                }
            });
        }
        
        function loadDocumentCount() {
            fetch('/api/documents')
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('docCount').textContent = data.documents.length;
                }
            });
        }
        
        function updateStats() {
            fetch('/api/stats')
            .then(response => response.json())
            .then(data => {
                if (data.success && data.stats) {
                    document.getElementById('totalDocsStat').textContent = data.stats.total_documents;
                    document.getElementById('totalChunksStat').textContent = data.stats.total_chunks;
                }
            });
        }
        
        // All event listeners are now inside DOMContentLoaded above
    </script>
</body>
</html>
'''

# ============ FLASK ROUTES ============
@app.route('/')
def home():
    """Home page"""
    stats = chat_manager.get_stats()
    
    # Check preloaded documents status
    preloaded_docs_info = []
    for doc_name in Config.PRELOADED_DOCS:
        doc_path = os.path.join("preloaded_docs", doc_name)
        if os.path.exists(doc_path):
            status = "✅ Loaded"
        else:
            status = "❌ Not found"
        preloaded_docs_info.append({
            'filename': doc_name,
            'status': status
        })
    
    status = "✅ System Ready" if chat_manager.model_ready else "🔄 Loading..."
    ai_model = "GPT4All" if not isinstance(chat_manager.model, EnhancedDemoModel) else "Demo Mode"
    
    return render_template_string(
        HOME_HTML,
        status=status,
        ai_model=ai_model,
        total_docs=stats['total_documents'],
        total_chunks=stats['total_chunks'],
        preloaded_docs=preloaded_docs_info,
        qr_code=QR_CODE,
        server_url=SERVER_URL,
        port=SERVER_PORT
    )

@app.route('/chat')
def chat():
    """Chat interface"""
    return CHAT_HTML

@app.route('/api/ask', methods=['POST'])
def ask():
    """Ask AI a question"""
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({
                'success': False,
                'error': 'No message provided'
            })
        
        # Set RAG mode
        rag_enabled = data.get('rag_enabled', True)
        chat_manager.rag_enabled = rag_enabled
        
        # Generate response
        response, metadata = chat_manager.generate_response(message)
        
        return jsonify({
            'success': True,
            'response': response,
            'rag_used': metadata['rag_used'],
            'response_time': metadata['response_time'],
            'chunks_retrieved': metadata['chunks_retrieved'],
            'documents_referenced': metadata.get('documents_referenced', [])
        })
        
    except Exception as e:
        logger.error(f"Error in /api/ask: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/upload', methods=['POST'])
def upload():
    """Upload documents"""
    try:
        if 'files' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No files provided'
            })
        
        files = request.files.getlist('files')
        processed = 0
        results = []
        
        for file in files:
            if file.filename == '':
                continue
            
            # Save file temporarily
            filename = file.filename
            filepath = os.path.join('uploads', f"{int(time.time())}_{filename}")
            
            try:
                file.save(filepath)
                
                # Add to vector store
                result = chat_manager.vector_store.add_document(filepath, filename)
                results.append(result)
                
                if result['success']:
                    processed += 1
                
                # Clean up
                try:
                    os.remove(filepath)
                except:
                    pass
                    
            except Exception as e:
                results.append({
                    'success': False,
                    'filename': filename,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'processed': processed,
            'total': len(files),
            'results': results
        })
        
    except Exception as e:
        logger.error(f"Error in /api/upload: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/documents', methods=['GET'])
def get_documents():
    """Get all documents"""
    try:
        documents = chat_manager.vector_store.get_documents()
        return jsonify({
            'success': True,
            'documents': documents,
            'count': len(documents)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/documents/<doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """Delete a document"""
    try:
        success = chat_manager.vector_store.delete_document(doc_id)
        return jsonify({
            'success': success,
            'message': 'Document deleted' if success else 'Document not found or preloaded'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/toggle_rag', methods=['POST'])
def toggle_rag():
    """Toggle RAG on/off"""
    try:
        rag_enabled = chat_manager.toggle_rag()
        return jsonify({
            'success': True,
            'rag_enabled': rag_enabled
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/stats', methods=['GET'])
def stats():
    """Get system statistics"""
    try:
        stats = chat_manager.get_stats()
        return jsonify({
            'success': True,
            'stats': stats
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'success': True,
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_ready': chat_manager.model_ready,
        'preloaded_docs': Config.PRELOADED_DOCS
    })

# ============ MAIN ============
if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 RAG CHAT SERVER WITH PRELOADED DOCUMENTS")
    print("="*60)
    
    # Check for required packages
    print("\n📦 Checking dependencies...")
    
    # Try to install missing packages
    try:
        import flask
        import flask_cors
        import qrcode
        print("✅ Flask and dependencies are installed")
    except ImportError:
        print("❌ Missing packages. Installing...")
        os.system(f"{sys.executable} -m pip install flask flask-cors qrcode[pil]")
    
    # Check for PDF support
    if not chat_manager.vector_store.doc_processor.pdf_supported:
        print("\n⚠️  PDF support not available")
        print("To enable PDF processing, install:")
        print("pip install pypdf2")
        print("\nYou can still upload TXT and JSON files.")
    
    # Check for AI model
    if isinstance(chat_manager.model, EnhancedDemoModel):
        print("\n⚠️  Running in DEMO MODE")
        print("For full AI capabilities, install:")
        print("pip install gpt4all")
        print("\nDemo mode includes knowledge about AI and DevOps.")
    else:
        print("\n✅ AI Model loaded successfully")
    
    # Check preloaded documents
    print("\n📚 Checking preloaded documents...")
    for doc_name in Config.PRELOADED_DOCS:
        doc_path = os.path.join("preloaded_docs", doc_name)
        if os.path.exists(doc_path):
            print(f"  ✅ Found: {doc_name}")
        else:
            print(f"  ⚠️  Missing: {doc_name}")
            print(f"     Place {doc_name} in the 'preloaded_docs' folder")
    
    stats = chat_manager.get_stats()
    print(f"\n📊 System Status:")
    print(f"  • Total Documents: {stats['total_documents']}")
    print(f"  • Total Chunks: {stats['total_chunks']}")
    print(f"  • Preloaded Documents: {stats['preloaded_documents']}")
    print(f"  • User Documents: {stats['user_documents']}")
    
    print(f"\n🌐 Server URL: {SERVER_URL}")
    print(f"📱 QR Code: Scan with phone camera")
    print(f"📁 Upload folder: uploads/")
    print(f"📚 Preloaded docs: preloaded_docs/")
    
    print("\n" + "="*60)
    print("✅ Server is ready! Access the chat at:")
    print(f"   {SERVER_URL}/chat")
    print("="*60 + "\n")
    
    # Start the server
    app.run(
        host='0.0.0.0',
        port=SERVER_PORT,
        debug=False,
        threaded=True
    )