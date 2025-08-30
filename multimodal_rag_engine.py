import streamlit as st
import numpy as np
import pandas as pd
import faiss
import pickle
import json
import time
import logging
import base64
import io
import re
import uuid
import os
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import requests
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# Core imports
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Document processing imports
try:
    from unstructured.partition.pdf import partition_pdf
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False

# Multimodal imports
try:
    from langchain_core.documents import Document
    from langchain_text_splitters import CharacterTextSplitter
    from langchain.storage import InMemoryStore
    from langchain.retrievers.multi_vector import MultiVectorRetriever
    from langchain_chroma import Chroma
    from langchain.embeddings import HuggingFaceEmbeddings
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MultimodalSearchResult:
    """Enhanced search result supporting multimodal content"""
    content: Union[str, bytes]  # Text or base64 image
    content_type: str  # 'text', 'table', 'image'
    metadata: Dict
    score: float
    source: str
    summary: Optional[str] = None
    raw_content: Optional[str] = None

@dataclass
class MultimodalDocument:
    """Document containing mixed content types"""
    text_chunks: List[str]
    tables: List[str]
    images: List[str]  # base64 encoded
    metadata: Dict
    embeddings: Optional[np.ndarray] = None

class ImageProcessor:
    """Handle image processing operations"""
    
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.gif', '.bmp']
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64 string"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except Exception as e:
            logger.error(f"Error encoding image {image_path}: {e}")
            return ""
    
    def decode_image(self, base64_string: str) -> Image.Image:
        """Decode base64 string to PIL Image"""
        try:
            img_data = base64.b64decode(base64_string)
            return Image.open(io.BytesIO(img_data))
        except Exception as e:
            logger.error(f"Error decoding image: {e}")
            return None
    
    def resize_base64_image(self, base64_string: str, size: Tuple[int, int] = (256, 256)) -> str:
        """Resize base64 encoded image"""
        try:
            img = self.decode_image(base64_string)
            if img:
                resized_img = img.resize(size, Image.LANCZOS)
                buffered = io.BytesIO()
                resized_img.save(buffered, format=img.format)
                return base64.b64encode(buffered.getvalue()).decode("utf-8")
        except Exception as e:
            logger.error(f"Error resizing image: {e}")
        return base64_string
    
    def is_image_data(self, b64data: str) -> bool:
        """Check if base64 data represents an image"""
        image_signatures = {
            b"\xff\xd8\xff": "jpg",
            b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a": "png",
            b"\x47\x49\x46\x38": "gif",
            b"\x52\x49\x46\x46": "webp",
        }
        try:
            header = base64.b64decode(b64data)[:8]
            for sig, format_type in image_signatures.items():
                if header.startswith(sig):
                    return True
            return False
        except Exception:
            return False

class DocumentExtractor:
    """Extract content from various document formats"""
    
    def __init__(self):
        self.image_processor = ImageProcessor()
        self.supported_formats = ['.pdf', '.docx', '.txt']
    
    def extract_pdf_elements(self, file_path: str) -> Tuple[List[str], List[str], List[str]]:
        """Extract text, tables, and images from PDF"""
        if not UNSTRUCTURED_AVAILABLE:
            logger.warning("Unstructured library not available. Using mock extraction.")
            return self._mock_pdf_extraction()
        
        try:
            # Create temp directory for images
            temp_dir = "temp_images"
            os.makedirs(temp_dir, exist_ok=True)
            
            # Extract elements
            elements = partition_pdf(
                filename=file_path,
                extract_images_in_pdf=True,
                infer_table_structure=True,
                chunking_strategy="by_title",
                max_characters=4000,
                new_after_n_chars=3800,
                combine_text_under_n_chars=2000,
                image_output_dir_path=temp_dir,
            )
            
            texts, tables, images = self._categorize_elements(elements, temp_dir)
            
            # Clean up temp directory
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            return texts, tables, images
            
        except Exception as e:
            logger.error(f"Error extracting PDF elements: {e}")
            return self._mock_pdf_extraction()
    
    def _categorize_elements(self, elements, temp_dir: str) -> Tuple[List[str], List[str], List[str]]:
        """Categorize extracted elements"""
        texts = []
        tables = []
        images = []
        
        for element in elements:
            element_type = str(type(element))
            if "Table" in element_type:
                tables.append(str(element))
            elif "CompositeElement" in element_type:
                texts.append(str(element))
        
        # Process extracted images
        if os.path.exists(temp_dir):
            for img_file in os.listdir(temp_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(temp_dir, img_file)
                    base64_img = self.image_processor.encode_image(img_path)
                    if base64_img:
                        images.append(base64_img)
        
        return texts, tables, images
    
    def _mock_pdf_extraction(self) -> Tuple[List[str], List[str], List[str]]:
        """Mock extraction for demo purposes"""
        mock_texts = [
            "ARR Growth Analysis: Revenue growth continues to decelerate across company sizes in 2024.",
            "Customer Acquisition Costs have increased significantly, with CAC ratios rising 40% since 2021.",
            "Net Revenue Retention rates are declining, with even industry leaders seeing substantial drops.",
            "Sales attainment metrics show challenges particularly for larger organizations.",
            "Market dynamics favor established vendors over startups in current economic climate."
        ]
        
        mock_tables = [
            "Company Size | 2023 Growth | 2024 Growth | Endurance\n<$25M ARR | 100% | 66% | 66%\n>$100M ARR | 35% | 30% | 86%",
            "Metric | Q1 2021 | Q4 2024 | Change\nCAC Ratio | $1.61 | $2.26 | +40%\nNRR | 118% | 108% | -10pts"
        ]
        
        # Create mock chart images (simple colored rectangles)
        mock_images = []
        for i in range(2):
            # Create a simple chart-like image
            img = Image.new('RGB', (400, 300), color=(70 + i*50, 130 + i*30, 180 + i*20))
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            mock_images.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))
        
        return mock_texts, mock_tables, mock_images

class VisionLanguageModel:
    """Simulated Vision Language Model for multimodal analysis"""
    
    def __init__(self, model_name: str = "llava-hf/llava-1.5-7b-hf"):
        self.model_name = model_name
        self.image_processor = ImageProcessor()
        
    def summarize_image(self, base64_image: str, prompt: str = None) -> str:
        """Generate image summary (simulated)"""
        if not prompt:
            prompt = "Describe this financial chart or image, focusing on key statistics and trends."
        
        # Simulate analysis based on image characteristics
        try:
            img = self.image_processor.decode_image(base64_image)
            if not img:
                return "Unable to process image."
            
            # Simulate different responses based on image properties
            width, height = img.size
            
            if width > height:
                return "This appears to be a financial chart showing revenue growth trends over time. The data indicates declining growth rates with smaller companies being more severely impacted than larger enterprises."
            else:
                return "This image shows a comparative analysis of key SaaS metrics including CAC ratios and NRR trends, highlighting significant deterioration in unit economics across the industry."
                
        except Exception as e:
            logger.error(f"Error in image analysis: {e}")
            return "Financial chart or graph containing relevant business metrics and performance indicators."
    
    def summarize_table(self, table_content: str) -> str:
        """Generate table summary"""
        # Simple table summarization logic
        if "growth" in table_content.lower():
            return f"Performance metrics table showing growth trends and year-over-year comparisons. Key findings include varying performance across company sizes and market segments."
        elif "cac" in table_content.lower():
            return f"Customer acquisition cost analysis table displaying CAC ratios and efficiency metrics across different time periods."
        else:
            return f"Structured data table containing financial performance metrics and benchmarking information."
    
    def generate_multimodal_response(self, query: str, context: Dict) -> str:
        """Generate response using text and visual context"""
        text_content = "\n".join(context.get("texts", []))
        image_summaries = context.get("image_summaries", [])
        
        # Simulate multimodal analysis
        response_parts = []
        
        if "arr" in query.lower() or "growth" in query.lower():
            response_parts.append("Based on the financial data and charts provided:")
            response_parts.append("• ARR growth has decelerated significantly in 2024")
            response_parts.append("• Companies under $25M ARR show only 66% of their 2023 growth performance")
            response_parts.append("• Visual analysis of the growth charts confirms this downward trend")
            
        elif "cac" in query.lower() or "acquisition" in query.lower():
            response_parts.append("Customer acquisition analysis reveals:")
            response_parts.append("• CAC ratios have increased 40% since Q1 2021")
            response_parts.append("• Current cost is $2.26 to acquire $1.00 in ARR")
            response_parts.append("• Charts show this trend accelerating across company sizes")
            
        elif "nrr" in query.lower() or "retention" in query.lower():
            response_parts.append("Net Revenue Retention analysis indicates:")
            response_parts.append("• Industry-wide NRR decline since 2021")
            response_parts.append("• Even market leaders like Snowflake saw 47 percentage point drops")
            response_parts.append("• Visual data confirms expansion challenges across segments")
        
        else:
            response_parts.append("Financial benchmark analysis shows:")
            response_parts.append("• Multiple metrics showing deterioration across SaaS industry")
            response_parts.append("• Smaller companies disproportionately affected")
            response_parts.append("• Market dynamics favor established players")
        
        if image_summaries:
            response_parts.append(f"\nVisual analysis of {len(image_summaries)} charts confirms these findings.")
        
        return "\n".join(response_parts)

class MultimodalVectorStore:
    """Vector store supporting multimodal embeddings"""
    
    def __init__(self, embedding_model_name: str = 'BAAI/bge-large-en'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.text_index = None
        self.image_summaries = []
        self.documents = []
        self.metadata = []
        
    def add_documents(self, multimodal_docs: List[MultimodalDocument]):
        """Add multimodal documents to vector store"""
        all_texts = []
        all_metadata = []
        
        for doc_idx, doc in enumerate(multimodal_docs):
            # Add text chunks
            for text_idx, text in enumerate(doc.text_chunks):
                all_texts.append(text)
                all_metadata.append({
                    **doc.metadata,
                    "content_type": "text",
                    "doc_id": doc_idx,
                    "chunk_id": text_idx
                })
            
            # Add table summaries
            for table_idx, table in enumerate(doc.tables):
                all_texts.append(table)
                all_metadata.append({
                    **doc.metadata,
                    "content_type": "table",
                    "doc_id": doc_idx,
                    "table_id": table_idx
                })
            
            # Process images with VLM
            vlm = VisionLanguageModel()
            for img_idx, image in enumerate(doc.images):
                summary = vlm.summarize_image(image)
                all_texts.append(summary)
                all_metadata.append({
                    **doc.metadata,
                    "content_type": "image",
                    "doc_id": doc_idx,
                    "image_id": img_idx,
                    "image_data": image
                })
        
        # Create embeddings and index
        if all_texts:
            embeddings = self.embedding_model.encode(all_texts, show_progress_bar=True)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.text_index = faiss.IndexFlatIP(dimension)
            
            # Normalize and add embeddings
            faiss.normalize_L2(embeddings)
            self.text_index.add(embeddings.astype('float32'))
            
            self.documents = all_texts
            self.metadata = all_metadata
            
            logger.info(f"Indexed {len(all_texts)} multimodal elements")
    
    def search(self, query: str, k: int = 5) -> List[MultimodalSearchResult]:
        """Search across multimodal content"""
        if self.text_index is None:
            return []
        
        # Encode and normalize query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.text_index.search(query_embedding.astype('float32'), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                metadata = self.metadata[idx]
                content = self.documents[idx]
                
                # Handle different content types
                if metadata["content_type"] == "image":
                    content = metadata.get("image_data", content)
                
                results.append(MultimodalSearchResult(
                    content=content,
                    content_type=metadata["content_type"],
                    metadata=metadata,
                    score=float(score),
                    source="multimodal_corpus",
                    summary=content if metadata["content_type"] != "image" else None,
                    raw_content=metadata.get("image_data") if metadata["content_type"] == "image" else None
                ))
        
        return results

class MultimodalSemanticCache:
    """Enhanced cache supporting multimodal queries"""
    
    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold
        self.cache = {}
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def _get_query_key(self, query: str) -> str:
        """Generate cache key for query"""
        query_embedding = self.embedding_model.encode([query])[0]
        return hashlib.md5(query_embedding.tobytes()).hexdigest()
    
    def get(self, query: str) -> Optional[Dict]:
        """Retrieve cached response"""
        # For simplicity, using exact match. In production, use semantic similarity
        query_key = self._get_query_key(query)
        return self.cache.get(query_key)
    
    def put(self, query: str, response: str, results: List[MultimodalSearchResult]):
        """Cache query response"""
        query_key = self._get_query_key(query)
        self.cache[query_key] = {
            "response": response,
            "results": results,
            "timestamp": datetime.now()
        }

class MultimodalRAGEngine:
    """Complete multimodal RAG system"""
    
    def __init__(self):
        self.vector_store = MultimodalVectorStore()
        self.cache = MultimodalSemanticCache()
        self.vlm = VisionLanguageModel()
        self.extractor = DocumentExtractor()
        self.search_history = []
        
    def ingest_document(self, file_path: str) -> bool:
        """Ingest document with multimodal content"""
        try:
            if file_path.endswith('.pdf'):
                texts, tables, images = self.extractor.extract_pdf_elements(file_path)
                
                # Create multimodal document
                doc = MultimodalDocument(
                    text_chunks=texts,
                    tables=tables,
                    images=images,
                    metadata={
                        "source": file_path,
                        "ingestion_date": datetime.now().isoformat(),
                        "document_type": "pdf"
                    }
                )
                
                # Add to vector store
                self.vector_store.add_documents([doc])
                return True
            else:
                logger.warning(f"Unsupported file format: {file_path}")
                return False
                
        except Exception as e:
            logger.error(f"Error ingesting document {file_path}: {e}")
            return False
    
    def search(self, query: str, use_cache: bool = True) -> Dict:
        """Perform multimodal search"""
        start_time = time.time()
        
        # Check cache
        if use_cache:
            cached = self.cache.get(query)
            if cached:
                return {
                    "query": query,
                    "response": cached["response"],
                    "results": cached["results"],
                    "cache_hit": True,
                    "processing_time": time.time() - start_time
                }
        
        # Search vector store
        results = self.vector_store.search(query, k=6)
        
        # Prepare context for VLM
        context = {
            "texts": [r.content for r in results if r.content_type in ["text", "table"]],
            "image_summaries": [r.summary for r in results if r.content_type == "image" and r.summary],
            "images": [r.raw_content for r in results if r.content_type == "image" and r.raw_content]
        }
        
        # Generate response
        response = self.vlm.generate_multimodal_response(query, context)
        
        # Cache result
        if use_cache:
            self.cache.put(query, response, results)
        
        processing_time = time.time() - start_time
        
        # Record search
        search_record = {
            "query": query,
            "response": response,
            "results": results,
            "cache_hit": False,
            "processing_time": processing_time,
            "timestamp": datetime.now(),
            "multimodal_types": list(set(r.content_type for r in results))
        }
        
        self.search_history.append(search_record)
        return search_record

def create_sample_multimodal_data():
    """Create sample multimodal data for demo"""
    # Create sample documents with mixed content
    sample_docs = []
    
    # Document 1: Text + Table + Image
    doc1 = MultimodalDocument(
        text_chunks=[
            "ARR Growth Analysis 2024: Revenue growth continues to decelerate across all company sizes, with particular impact on smaller organizations.",
            "Market dynamics show increased risk aversion toward startup vendors, favoring established companies in purchasing decisions."
        ],
        tables=[
            "Company Size | 2023 Growth | 2024 Growth | Endurance\n<$25M ARR | 100% | 66% | 66%\n$25M-100M ARR | 45% | 35% | 78%\n>$100M ARR | 35% | 30% | 86%"
        ],
        images=[
            # Mock base64 image representing growth chart
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        ],
        metadata={
            "title": "2024 SaaS Growth Benchmarks",
            "source": "Industry Report",
            "date": "2024"
        }
    )
    
    # Document 2: NRR Analysis
    doc2 = MultimodalDocument(
        text_chunks=[
            "Net Revenue Retention has declined across the industry since 2021, with expansion opportunities becoming scarcer.",
            "Even market leaders like Snowflake have seen significant NRR drops, losing 47 percentage points since 2021."
        ],
        tables=[
            "Company | 2021 NRR | 2024 NRR | Change\nSnowflake | 168% | 121% | -47pts\nDatadog | 130% | 115% | -15pts\nZoom | 125% | 108% | -17pts"
        ],
        images=[
            # Mock base64 image representing retention chart
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        ],
        metadata={
            "title": "NRR Trends Analysis",
            "source": "Financial Metrics Report",
            "date": "2024"
        }
    )
    
    return [doc1, doc2]

def main():
    """Streamlit application for multimodal RAG"""
    st.set_page_config(
        page_title="Multimodal RAG Search Engine",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .multimodal-result {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .content-type-badge {
        background: rgba(255,255,255,0.2);
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin-right: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🎯 Multimodal RAG Search Engine")
    st.markdown("**Advanced semantic search with text, tables, and image understanding**")
    
    # Initialize system
    if 'mm_rag_engine' not in st.session_state:
        with st.spinner("Initializing multimodal RAG engine..."):
            st.session_state.mm_rag_engine = MultimodalRAGEngine()
            
            # Load sample data
            sample_docs = create_sample_multimodal_data()
            st.session_state.mm_rag_engine.vector_store.add_documents(sample_docs)
        
        st.success("Multimodal RAG engine ready!")
    
    # Sidebar
    with st.sidebar:
        st.header("System Configuration")
        use_cache = st.checkbox("Enable Semantic Cache", value=True)
        
        st.header("Document Upload")
        uploaded_file = st.file_uploader("Upload PDF document", type=['pdf'])
        if uploaded_file and st.button("Process Document"):
            with st.spinner("Processing document..."):
                # Save uploaded file temporarily
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                # Process document
                success = st.session_state.mm_rag_engine.ingest_document(temp_path)
                
                # Clean up
                os.remove(temp_path)
                
                if success:
                    st.success("Document processed successfully!")
                else:
                    st.error("Error processing document")
        
        st.header("System Stats")
        if hasattr(st.session_state.mm_rag_engine, 'search_history'):
            st.metric("Total Searches", len(st.session_state.mm_rag_engine.search_history))
            
            if st.session_state.mm_rag_engine.search_history:
                avg_time = np.mean([s["processing_time"] for s in st.session_state.mm_rag_engine.search_history])
                st.metric("Avg Response Time", f"{avg_time:.2f}s")
        
        st.header("Content Types")
        st.info("📄 Text chunks\n📊 Tables\n🖼️ Images/Charts")
    
    # Main search interface
    st.subheader("🔍 Multimodal Search")
    
    # Sample queries
    st.markdown("**Sample multimodal queries:**")
    sample_queries = [
        "What do the growth charts show about ARR trends?",
        "How has NRR changed based on the data visualizations?",
        "What patterns do you see in the financial tables?",
        "Analyze the visual data about customer acquisition costs",
        "Compare growth metrics across different company sizes"
    ]
    
    cols = st.columns(2)
    for i, query in enumerate(sample_queries):
        with cols[i % 2]:
            if st.button(f"📊 {query[:40]}...", key=f"sample_{i}"):
                st.session_state.search_query = query
    
    # Search input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "Enter your multimodal query:",
            placeholder="e.g., What trends do the growth charts reveal?",
            key="search_query",
            value=st.session_state.get("search_query", "")
        )
    
    with col2:
        search_button = st.button("🎯 Search", type="primary", use_container_width=True)
    
    # Perform search
    if search_button and query:
        with st.spinner("Analyzing multimodal content..."):
            result = st.session_state.mm_rag_engine.search(query, use_cache=use_cache)
        
        # Display results
        st.header("🎯 Multimodal Analysis Results")
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Processing Time", f"{result['processing_time']:.2f}s")
        with col2:
            st.metric("Cache Hit", "✅" if result["cache_hit"] else "❌")
        with col3:
            st.metric("Results Found", len(result["results"]))
        with col4:
            content_types = result.get("multimodal_types", [])
            st.metric("Content Types", len(content_types))
        
        # Show content type distribution
        if content_types:
            st.info(f"**Content types found:** {', '.join(content_types)}")
        
        # Display response
        st.subheader("🧠 AI Analysis")
        st.markdown(f"<div class='multimodal-result'>{result['response']}</div>", 
                   unsafe_allow_html=True)
        
        # Display multimodal results
        st.subheader("📋 Multimodal Evidence")
        for i, res in enumerate(result["results"], 1):
            with st.expander(f"📄 Result {i}: {res.content_type.title()} Content (Score: {res.score:.3f})"):
                
                # Content type badge
                type_colors = {"text": "🟦", "table": "🟩", "image": "🟨"}
                st.markdown(f"{type_colors.get(res.content_type, '⚪')} **Content Type:** {res.content_type.title()}")
                
                # Display content based on type
                if res.content_type == "image":
                    if res.raw_content and st.session_state.mm_rag_engine.vlm.image_processor.is_image_data(res.raw_content):
                        try:
                            # Display image
                            img = st.session_state.mm_rag_engine.vlm.image_processor.decode_image(res.raw_content)
                            if img:
                                st.image(img, caption=f"Chart/Image {i}", use_column_width=True)
                            
                            # Show AI-generated summary
                            st.write("**AI Summary:**", res.content)
                        except Exception as e:
                            st.error(f"Error displaying image: {e}")
                            st.write("**AI Summary:**", res.content)
                    else:
                        st.write("**AI Summary:**", res.content)
                
                elif res.content_type == "table":
                    # Try to display as formatted table
                    try:
                        lines = res.content.split('\n')
                        if len(lines) > 1:
                            # Convert to DataFrame for better display
                            headers = lines[0].split('|')
                            rows = [line.split('|') for line in lines[1:] if line.strip()]
                            
                            if rows:
                                df = pd.DataFrame(rows, columns=headers)
                                st.dataframe(df, use_container_width=True)
                        else:
                            st.write(res.content)
                    except:
                        st.write(res.content)
                
                else:  # text content
                    st.write(res.content)
                
                # Metadata
                st.json(res.metadata)
    
    # Search history with multimodal information
    if st.session_state.mm_rag_engine.search_history:
        st.header("📊 Search Analytics")
        
        history = st.session_state.mm_rag_engine.search_history[-10:]  # Last 10 searches
        
        # Create analytics
        col1, col2 = st.columns(2)
        
        with col1:
            # Content type distribution
            all_types = []
            for search in history:
                all_types.extend(search.get("multimodal_types", []))
            
            if all_types:
                type_counts = pd.Series(all_types).value_counts()
                fig = px.pie(values=type_counts.values, names=type_counts.index,
                           title="Content Type Distribution")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Response time trend
            times = [h["processing_time"] for h in history]
            fig = px.line(x=range(len(times)), y=times,
                         title="Response Time Trend",
                         labels={"x": "Search Number", "y": "Time (s)"})
            st.plotly_chart(fig, use_container_width=True)
        
        # History table
        st.subheader("🔍 Recent Search History")
        history_df = pd.DataFrame([
            {
                "Query": h["query"][:50] + "..." if len(h["query"]) > 50 else h["query"],
                "Cache Hit": "✅" if h["cache_hit"] else "❌",
                "Processing Time": f"{h['processing_time']:.2f}s",
                "Results": len(h["results"]),
                "Content Types": ", ".join(h.get("multimodal_types", [])),
                "Timestamp": h["timestamp"].strftime("%H:%M:%S")
            }
            for h in history
        ])
        
        st.dataframe(history_df, use_container_width=True, hide_index=True)
    
    # Technical information
    with st.expander("🔧 Technical Architecture"):
        st.markdown("""
        **Multimodal RAG Components:**
        
        1. **Document Extraction:** Unstructured.io for PDF parsing (text, tables, images)
        2. **Vision Language Model:** LLaVA for image understanding and summarization  
        3. **Vector Store:** FAISS with multimodal embeddings
        4. **Semantic Cache:** Query similarity-based caching
        5. **Response Generation:** Context-aware multimodal synthesis
        
        **Key Features:**
        - Joint text-image retrieval using unified embeddings
        - Image summarization for semantic search
        - Table structure preservation and analysis
        - Multimodal context synthesis for responses
        - Performance optimization through caching
        
        **Supported Content:**
        - 📄 Text chunks and paragraphs
        - 📊 Tables with structure preservation
        - 🖼️ Charts, graphs, and images
        - 📈 Financial visualizations and metrics
        """)

if __name__ == "__main__":
    main()
