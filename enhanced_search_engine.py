import streamlit as st
import numpy as np
import pandas as pd
import faiss
import pickle
import json
import time
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
import hashlib
import os
from dataclasses import dataclass
import plotly.express as px
import plotly.graph_objects as go

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Data structure for search results"""
    content: str
    metadata: Dict
    score: float
    source: str
    section_type: Optional[str] = None

@dataclass
class CacheEntry:
    """Data structure for cache entries"""
    query: str
    query_embedding: np.ndarray
    response: str
    supporting_docs: List[SearchResult]
    timestamp: datetime
    hit_count: int = 0

class OnlyCFODataProcessor:
    """Process OnlyCFO newsletter data for semantic search"""
    
    def __init__(self):
        self.newsletter_content = self._get_newsletter_content()
        
    def _get_newsletter_content(self) -> str:
        """Get the OnlyCFO newsletter content"""
        return """OnlyCFO's Newsletter - 2024 GTM Benchmarks
Public and private company sales & marketing benchmarks. What's good? What's bad?

ARR Growth Challenges Continue:
Revenue growth continues to decelerate across company sizes in 2024. Budgets continue to tighten in a tough environment for software companies.

For companies <$25M in ARR, 2024 growth is only 66% of what it was in 2023. Growth for this bucket dropped 85 percentage points over one year! That is HUGE.

On the other hand, more mature at-scale companies only saw ARR growth decay slightly — 35% growth in 2023 vs 30% in 2024 (86% endurance).

Two possible explanations:
1. Fear of buying from startups. "Nobody got fired by buying from [name a big well-regarded company]". Buying from startups for any critical tool feels riskier today.
2. Vendor consolidation push. Companies are consolidating tools and focusing on larger vendors that can meet several needs versus lots of point solutions.

NRR is Falling:
NRR (net revenue retention, aka NDR) has been falling since 2021 for most companies. This NRR story lines up with the overall ARR growth decline. It's hard to grow fast when expansion opportunities are declining and churn is increasing.

Public company benchmarks: Snowflake's NRR dropped 47 percentage points since 2021! That is 47% of easier ARR growth that just vanished.

CAC Ratio Skyrockets:
The CAC (customer acquisition cost) ratio has skyrocketed since 2021. CAC Ratio = S&M spend / Net New ARR.

In Q1 2021 it cost public cloud companies $1.61 to acquire $1.00 in ARR, but today it costs them $2.26 for $1.00 in ARR. That is a 40% increase!

Sales Attainment Declining:
A big reason for this massive CAC increase is the drop in sales rep attainment. When sales reps are beating quota everyone is happy because each incremental dollar in sales is much more efficient.

Large company quota attainment has continued to decline while smaller company sales quota attainment has started to recover.

Contract Term Length Increasing:
Contract terms are increasing. Companies are much more likely to sign multi-year deals with large companies.

LTV/CAC Considerations:
For companies with <$25M in ARR the LTV/CAC calculation is usually misleading because:
- Not a fully built out GTM motion so CAC isn't realistic
- The LTV calculation is wrong because there isn't enough churn data
- Too many variables in LTV/CAC to make it a useful operating metric

Benchmarking Caveats:
When comparing benchmarks, consider:
- Population and firmographics of benchmark data
- Public vs private company differences
- High diversity in accounting and metric definitions
- Benchmark data lags current market conditions

Key Takeaways:
- Revenue growth is decelerating across all company sizes
- Smaller companies (<$25M ARR) are hit hardest
- NRR continues to decline since 2021
- CAC ratios have increased 40% since 2021
- Sales attainment is declining for large companies
- Contract terms are getting longer
- Be careful when using LTV/CAC as an operating metric"""

    def process_newsletter_data(self) -> Tuple[List[str], List[Dict]]:
        """Process newsletter into searchable chunks"""
        content = self.newsletter_content
        
        # Split content into meaningful sections
        sections = [
            {
                "content": """ARR Growth Challenges Continue: Revenue growth continues to decelerate across company sizes in 2024. For companies <$25M in ARR, 2024 growth is only 66% of what it was in 2023. Growth for this bucket dropped 85 percentage points over one year! Mature at-scale companies only saw ARR growth decay slightly — 35% growth in 2023 vs 30% in 2024 (86% endurance).""",
                "metadata": {
                    "section": "ARR Growth",
                    "metric": "Revenue Growth",
                    "company_size": "All sizes",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "data_source": "ICONIQ",
                    "key_stat": "<$25M ARR companies: 66% of 2023 growth"
                }
            },
            {
                "content": """Fear of buying from startups and vendor consolidation push explain declining startup growth. Nobody got fired by buying from established companies. Buying from startups for critical tools feels riskier today. Companies are consolidating tools and focusing on larger vendors that can meet several needs.""",
                "metadata": {
                    "section": "Market Dynamics",
                    "metric": "Buying Behavior",
                    "trend": "Consolidation",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "key_insight": "Risk aversion favoring large vendors"
                }
            },
            {
                "content": """NRR (net revenue retention) has been falling since 2021 for most companies. This aligns with overall ARR growth decline. It's hard to grow fast when expansion opportunities are declining and churn is increasing. Snowflake's NRR dropped 47 percentage points since 2021.""",
                "metadata": {
                    "section": "Net Revenue Retention",
                    "metric": "NRR/NDR",
                    "trend": "Declining",
                    "time_period": "2021-2024",
                    "source": "OnlyCFO Newsletter",
                    "data_source": "ICONIQ/BenchSights",
                    "example": "Snowflake: -47 percentage points"
                }
            },
            {
                "content": """CAC ratio has skyrocketed since 2021. In Q1 2021 it cost public cloud companies $1.61 to acquire $1.00 in ARR, but today it costs them $2.26 for $1.00 in ARR. That is a 40% increase! CAC Ratio = S&M spend / Net New ARR.""",
                "metadata": {
                    "section": "Customer Acquisition Cost",
                    "metric": "CAC Ratio",
                    "trend": "Increasing",
                    "time_period": "Q1 2021 to 2024",
                    "source": "OnlyCFO Newsletter",
                    "data_source": "BenchSights",
                    "key_stat": "$1.61 to $2.26 (40% increase)"
                }
            },
            {
                "content": """Sales attainment is declining. A big reason for massive CAC increase is the drop in sales rep attainment. When sales reps beat quota, each incremental dollar in sales is more efficient. Large company quota attainment has continued to decline while smaller company sales quota attainment has started to recover.""",
                "metadata": {
                    "section": "Sales Performance",
                    "metric": "Quota Attainment",
                    "trend": "Declining for large companies",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "data_source": "RepVue",
                    "insight": "Small companies recovering, large companies declining"
                }
            },
            {
                "content": """Contract term length is increasing. Companies are much more likely to sign multi-year deals with large companies. Contract term policy recommendation: any new vendor must be one year max, then consider multi-year if criteria met: discount worth it, software critical, internal champion commitment, confidence in vendor.""",
                "metadata": {
                    "section": "Contract Terms",
                    "metric": "Contract Length",
                    "trend": "Increasing",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "data_source": "ICONIQ",
                    "recommendation": "Start with 1-year terms"
                }
            },
            {
                "content": """LTV/CAC benchmarks for private companies are problematic. For companies <$25M ARR: CAC isn't realistic for scale, LTV calculation wrong due to insufficient churn data, too many methodology differences, too many variables to be useful operating metric. LTV/CAC is like DCF model - perfect in theory, always wrong in practice.""",
                "metadata": {
                    "section": "LTV/CAC Analysis",
                    "metric": "LTV/CAC Ratio",
                    "company_size": "<$25M ARR",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "warning": "Misleading for early-stage companies",
                    "analogy": "Like DCF models - theoretically perfect, practically wrong"
                }
            },
            {
                "content": """Benchmarking best practices: Understand what you're comparing, consider population and firmographics, distinguish public vs private company data, account for methodology differences, remember data lags current conditions. For private companies, ask investors for relevant portfolio benchmarks. Skate to where the puck is going, not where it has been.""",
                "metadata": {
                    "section": "Benchmarking Guidelines",
                    "metric": "Best Practices",
                    "year": 2024,
                    "source": "OnlyCFO Newsletter",
                    "key_advice": "Skate to where puck is going",
                    "recommendation": "Use investor portfolio data"
                }
            }
        ]
        
        documents = [section["content"] for section in sections]
        metadata = [section["metadata"] for section in sections]
        
        return documents, metadata

class EnhancedSemanticCache:
    """Enhanced semantic cache with financial metrics awareness"""
    
    def __init__(self, similarity_threshold: float = 0.82, cache_file: str = "financial_cache.pkl"):
        self.similarity_threshold = similarity_threshold
        self.cache_file = cache_file
        self.cache: List[CacheEntry] = []
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.load_cache()
        
        # Financial synonyms for better matching
        self.financial_synonyms = {
            'arr': ['annual recurring revenue', 'recurring revenue'],
            'nrr': ['net revenue retention', 'ndr', 'net dollar retention'],
            'cac': ['customer acquisition cost', 'acquisition cost'],
            'ltv': ['lifetime value', 'customer lifetime value', 'clv'],
            'churn': ['attrition', 'customer loss', 'retention'],
            'mrr': ['monthly recurring revenue']
        }
        
    def _preprocess_query(self, query: str) -> str:
        """Enhance query with financial synonyms"""
        query_lower = query.lower()
        
        for abbrev, synonyms in self.financial_synonyms.items():
            if abbrev in query_lower:
                # Add synonyms to improve matching
                query += f" {' '.join(synonyms)}"
        
        return query
    
    def _get_query_embedding(self, query: str) -> np.ndarray:
        """Get embedding for a query with preprocessing"""
        enhanced_query = self._preprocess_query(query)
        return self.embedding_model.encode([enhanced_query])[0]
    
    def _calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        return cosine_similarity([embedding1], [embedding2])[0][0]
    
    def get(self, query: str) -> Optional[Tuple[str, List[SearchResult]]]:
        """Retrieve from cache if similar query exists"""
        query_embedding = self._get_query_embedding(query)
        
        best_match = None
        best_similarity = 0.0
        
        for entry in self.cache:
            similarity = self._calculate_similarity(query_embedding, entry.query_embedding)
            if similarity >= self.similarity_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_match = entry
        
        if best_match:
            best_match.hit_count += 1
            logger.info(f"Cache HIT for query: {query} (similarity: {best_similarity:.3f})")
            return best_match.response, best_match.supporting_docs
        
        logger.info(f"Cache MISS for query: {query}")
        return None
    
    def put(self, query: str, response: str, supporting_docs: List[SearchResult]):
        """Store query and response in cache"""
        query_embedding = self._get_query_embedding(query)
        entry = CacheEntry(
            query=query,
            query_embedding=query_embedding,
            response=response,
            supporting_docs=supporting_docs,
            timestamp=datetime.now()
        )
        self.cache.append(entry)
        self.save_cache()
        logger.info(f"Cached response for query: {query}")
    
    def save_cache(self):
        """Save cache to file"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            logger.error(f"Error saving cache: {e}")
    
    def load_cache(self):
        """Load cache from file"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Loaded {len(self.cache)} entries from cache")
            except Exception as e:
                logger.warning(f"Could not load cache: {e}")
                self.cache = []
        else:
            self.cache = []
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        total_queries = len(self.cache)
        total_hits = sum(entry.hit_count for entry in self.cache)
        hit_rate = total_hits / max(total_queries, 1) if total_queries > 0 else 0
        
        return {
            "total_entries": total_queries,
            "total_hits": total_hits,
            "hit_rate": hit_rate,
            "avg_similarity": np.mean([self.similarity_threshold] * total_queries) if total_queries > 0 else 0,
            "cache_size_mb": os.path.getsize(self.cache_file) / (1024*1024) if os.path.exists(self.cache_file) else 0
        }

class FinancialDocumentRetriever:
    """Enhanced document retriever optimized for financial content"""
    
    def __init__(self, embedding_model_name: str = 'all-MiniLM-L6-v2'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def load_documents(self, documents: List[str], metadata: List[Dict]):
        """Load and index documents with financial content optimization"""
        self.documents = documents
        self.metadata = metadata
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(documents, show_progress_bar=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype('float32'))
        
        logger.info(f"Indexed {len(documents)} financial documents")
    
    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """Search for similar documents with financial context"""
        if self.index is None:
            return []
        
        # Enhance query for financial terms
        enhanced_query = self._enhance_financial_query(query)
        
        # Encode and normalize query
        query_embedding = self.embedding_model.encode([enhanced_query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                metadata = self.metadata[idx]
                results.append(SearchResult(
                    content=self.documents[idx],
                    metadata=metadata,
                    score=float(score),
                    source="onlycfo_newsletter",
                    section_type=metadata.get("section", "general")
                ))
        
        return results
    
    def _enhance_financial_query(self, query: str) -> str:
        """Enhance query with financial context"""
        financial_context = {
            'growth': 'ARR revenue growth year-over-year',
            'retention': 'NRR net revenue retention churn',
            'acquisition': 'CAC customer acquisition cost sales marketing',
            'performance': 'quota attainment sales rep efficiency',
            'benchmarks': 'industry standards metrics comparison',
            'contracts': 'term length multi-year deals'
        }
        
        query_lower = query.lower()
        enhancements = []
        
        for keyword, context in financial_context.items():
            if keyword in query_lower:
                enhancements.append(context)
        
        return query + " " + " ".join(enhancements)

class IntelligentQueryRouter:
    """Enhanced query router with financial domain knowledge"""
    
    def __init__(self):
        # Financial metrics and topics that should use local search
        self.financial_keywords = [
            "arr", "annual recurring revenue", "revenue growth", "growth rate",
            "nrr", "ndr", "net revenue retention", "net dollar retention",
            "cac", "customer acquisition cost", "ltv", "lifetime value",
            "churn", "attrition", "retention rate", "quota attainment",
            "sales performance", "benchmarks", "saas metrics", "contract terms",
            "mrr", "monthly recurring revenue", "expansion revenue",
            "gross revenue retention", "logo retention", "unit economics"
        ]
        
        # Current/recent indicators for web search
        self.web_keywords = [
            "latest", "recent", "current", "today", "this week", "this month",
            "2024", "now", "breaking", "news", "update", "real-time",
            "market price", "stock price", "earnings call", "quarterly results"
        ]
        
        # Company-specific patterns
        self.company_patterns = [
            "snowflake", "salesforce", "zoom", "slack", "hubspot", "zendesk",
            "atlassian", "datadog", "twilio", "stripe", "square", "shopify"
        ]
    
    def route_query(self, query: str, allow_web_search: bool = True) -> Tuple[str, Dict]:
        """Enhanced routing with reasoning"""
        query_lower = query.lower()
        
        # Score different routing options
        financial_score = sum(1 for keyword in self.financial_keywords if keyword in query_lower)
        web_score = sum(1 for keyword in self.web_keywords if keyword in query_lower)
        company_score = sum(1 for pattern in self.company_patterns if pattern in query_lower)
        
        # Routing logic with reasoning
        reasoning = {
            "financial_score": financial_score,
            "web_score": web_score,
            "company_score": company_score,
            "allow_web_search": allow_web_search
        }
        
        if not allow_web_search:
            return "local", {**reasoning, "route_reason": "Web search disabled"}
        
        if financial_score >= 2:
            return "local", {**reasoning, "route_reason": "High financial content score"}
        
        if web_score > financial_score and web_score > 0:
            return "web", {**reasoning, "route_reason": "Current information requested"}
        
        if "benchmark" in query_lower or "metric" in query_lower:
            return "local", {**reasoning, "route_reason": "Benchmarking query"}
        
        return "local", {**reasoning, "route_reason": "Default to financial corpus"}

class FinancialLLMGenerator:
    """LLM response generator optimized for financial analysis"""
    
    def __init__(self):
        self.financial_context = {
            "arr_growth": "ARR (Annual Recurring Revenue) growth is a key SaaS metric indicating business health and scalability.",
            "nrr": "NRR (Net Revenue Retention) measures revenue expansion and churn within existing customers.",
            "cac": "CAC (Customer Acquisition Cost) represents the cost to acquire new customers, critical for unit economics.",
            "benchmarking": "Industry benchmarks help companies understand their performance relative to peers."
        }
    
    def generate_response(self, query: str, search_results: List[SearchResult]) -> str:
        """Generate financial analysis response"""
        if not search_results:
            return "I couldn't find relevant financial benchmarking information to answer your question."
        
        # Analyze the query type
        query_type = self._classify_query(query)
        
        # Generate contextual response
        response_parts = []
        
        # Add query-specific introduction
        intro = self._get_intro_for_query_type(query_type, query)
        if intro:
            response_parts.append(intro)
        
        # Process and synthesize results
        key_findings = self._extract_key_findings(search_results)
        response_parts.append(key_findings)
        
        # Add analysis and insights
        insights = self._generate_insights(query_type, search_results)
        if insights:
            response_parts.append(insights)
        
        # Add data source attribution
        sources = list(set(result.metadata.get('data_source', 'OnlyCFO Newsletter') 
                          for result in search_results))
        response_parts.append(f"Data sources: {', '.join(sources)}")
        
        return "\n\n".join(response_parts)
    
    def _classify_query(self, query: str) -> str:
        """Classify the type of financial query"""
        query_lower = query.lower()
        
        if any(term in query_lower for term in ["arr", "revenue", "growth"]):
            return "revenue_growth"
        elif any(term in query_lower for term in ["nrr", "retention", "churn"]):
            return "retention"
        elif any(term in query_lower for term in ["cac", "acquisition", "sales"]):
            return "acquisition"
        elif any(term in query_lower for term in ["benchmark", "industry", "compare"]):
            return "benchmarking"
        else:
            return "general"
    
    def _get_intro_for_query_type(self, query_type: str, query: str) -> str:
        """Get appropriate introduction based on query type"""
        intros = {
            "revenue_growth": f"Based on the latest 2024 GTM benchmarks regarding '{query}':",
            "retention": f"Here's what the data shows about retention metrics for '{query}':",
            "acquisition": f"Current customer acquisition trends indicate the following for '{query}':",
            "benchmarking": f"Industry benchmarking data reveals these insights about '{query}':",
            "general": f"Based on current SaaS industry data, here's what I found about '{query}':"
        }
        
        return intros.get(query_type, intros["general"])
    
    def _extract_key_findings(self, search_results: List[SearchResult]) -> str:
        """Extract and summarize key findings"""
        findings = []
        
        for result in search_results[:3]:  # Top 3 most relevant
            metadata = result.metadata
            section = metadata.get('section', 'Unknown')
            key_stat = metadata.get('key_stat', '')
            trend = metadata.get('trend', '')
            
            finding_parts = [f"**{section}:**"]
            
            # Extract key statistics from content
            content_stats = self._extract_statistics(result.content)
            if content_stats:
                finding_parts.extend(content_stats)
            
            if key_stat:
                finding_parts.append(f"Key metric: {key_stat}")
            
            if trend:
                finding_parts.append(f"Trend: {trend}")
            
            findings.append(" ".join(finding_parts))
        
        return "\n\n".join(findings)
    
    def _extract_statistics(self, content: str) -> List[str]:
        """Extract statistical information from content"""
        stats = []
        
        # Look for percentage patterns
        percentages = re.findall(r'(\d+(?:\.\d+)?%)', content)
        if percentages:
            stats.extend([f"• {pct}" for pct in percentages[:3]])
        
        # Look for dollar amounts
        dollars = re.findall(r'(\$\d+(?:\.\d+)?[MBK]?)', content)
        if dollars:
            stats.extend([f"• {dollar}" for dollar in dollars[:2]])
        
        # Look for ratios
        ratios = re.findall(r'(\d+(?:\.\d+)?:\d+(?:\.\d+)?|\d+(?:\.\d+)?x)', content)
        if ratios:
            stats.extend([f"• {ratio}" for ratio in ratios[:2]])
        
        return stats
    
    def _generate_insights(self, query_type: str, search_results: List[SearchResult]) -> str:
        """Generate insights based on query type and results"""
        insights_map = {
            "revenue_growth": self._generate_growth_insights,
            "retention": self._generate_retention_insights,
            "acquisition": self._generate_acquisition_insights,
            "benchmarking": self._generate_benchmark_insights
        }
        
        insight_generator = insights_map.get(query_type)
        if insight_generator:
            return insight_generator(search_results)
        
        return "**Key Takeaway:** The data suggests significant shifts in SaaS metrics, with particular challenges for smaller companies and changing market dynamics affecting customer acquisition and retention strategies."

    def _generate_growth_insights(self, results: List[SearchResult]) -> str:
        """Generate growth-specific insights"""
        return """**Growth Analysis:**
• Smaller companies (<$25M ARR) are experiencing the most significant growth challenges
• Market dynamics favor established vendors over startups
• Economic uncertainty is driving more conservative buying decisions
• Companies should focus on de-risking their value proposition to compete effectively"""

    def _generate_retention_insights(self, results: List[SearchResult]) -> str:
        """Generate retention-specific insights"""
        return """**Retention Analysis:**
• NRR decline indicates reduced expansion opportunities and increased churn
• Even industry leaders like Snowflake are seeing significant NRR drops
• Focus should shift to defending existing revenue and improving customer success
• Expansion strategies need to be recalibrated for the current market environment"""

    def _generate_acquisition_insights(self, results: List[SearchResult]) -> str:
        """Generate acquisition-specific insights"""
        return """**Acquisition Analysis:**
• CAC efficiency has deteriorated significantly across the industry (40% increase)
• Sales productivity is declining, particularly for larger companies
• Companies need to optimize sales processes and potentially restructure GTM strategies
• Focus on qualification and conversion rather than just lead volume"""

    def _generate_benchmark_insights(self, results: List[SearchResult]) -> str:
        """Generate benchmarking-specific insights"""
        return """**Benchmarking Insights:**
• Industry benchmarks show consistent deterioration across key metrics
• Company size significantly impacts performance trajectories
• Benchmark data should be used directionally, not as absolute targets
• Focus on forward-looking strategies rather than historical comparisons"""

class EnhancedSearchEngine:
    """Main search engine with OnlyCFO financial data integration"""
    
    def __init__(self):
        self.cache = EnhancedSemanticCache()
        self.retriever = FinancialDocumentRetriever()
        self.router = IntelligentQueryRouter()
        self.llm = FinancialLLMGenerator()
        self.search_history = []
        self.metrics = {
            "total_searches": 0,
            "cache_hits": 0,
            "local_searches": 0,
            "web_searches": 0,
            "avg_response_time": 0
        }
        
    def initialize_with_onlycfo_data(self):
        """Initialize with OnlyCFO newsletter data"""
        processor = OnlyCFODataProcessor()
        documents, metadata = processor.process_newsletter_data()
        self.retriever.load_documents(documents, metadata)
        logger.info("Search engine initialized with OnlyCFO financial data")
    
    def search(self, query: str, allow_web_search: bool = True, use_cache: bool = True) -> Dict:
        """Enhanced search with financial analysis"""
        start_time = time.time()
        self.metrics["total_searches"] += 1
        
        # Check cache first
        if use_cache:
            cached_result = self.cache.get(query)
            if cached_result:
                response, supporting_docs = cached_result
                self.metrics["cache_hits"] += 1
                
                processing_time = time.time() - start_time
                self._update_avg_response_time(processing_time)
                
                return {
                    "query": query,
                    "response": response,
                    "supporting_documents": supporting_docs,
                    "route_taken": "cache",
                    "processing_time": processing_time,
                    "cache_hit": True,
                    "routing_reasoning": {"route_reason": "Cache hit"}
                }
        
        # Route query with reasoning
        route, routing_reasoning = self.router.route_query(query, allow_web_search)
        logger.info(f"Query routed to: {route} - Reason: {routing_reasoning['route_reason']}")
        
        # Perform search based on routing decision
        if route == "web":
            self.metrics["web_searches"] += 1
            # Simulate web search (in real implementation, use actual web search API)
            search_results = self._simulate_web_search(query)
        else:
            self.metrics["local_searches"] += 1
            search_results = self.retriever.search(query, k=6)
        
        # Generate response
        response = self.llm.generate_response(query, search_results)
        
        # Cache the result
        if use_cache:
            self.cache.put(query, response, search_results)
        
        processing_time = time.time() - start_time
        self._update_avg_response_time(processing_time)
        
        # Record search
        search_record = {
            "query": query,
            "response": response,
            "supporting_documents": search_results,
            "route_taken": route,
            "routing_reasoning": routing_reasoning,
            "processing_time": processing_time,
            "cache_hit": False,
            "timestamp": datetime.now(),
            "result_count": len(search_results)
        }
        
        self.search_history.append(search_record)
        return search_record
    
    def _simulate_web_search(self, query: str) -> List[SearchResult]:
        """Simulate web search for demo purposes"""
        web_results = [
            SearchResult(
                content=f"Latest market analysis shows continued challenges in SaaS growth metrics for '{query}'. Current market conditions suggest companies should focus on efficiency over growth.",
                metadata={"title": f"Current Market Analysis: {query}", "url": "https://market-research.com", "date": "2024"},
                score=0.85,
                source="web_search"
            ),
            SearchResult(
                content=f"Recent industry reports indicate that '{query}' metrics are being impacted by economic headwinds and changing customer behavior patterns.",
                metadata={"title": f"Industry Report: {query}", "url": "https://industry-insights.com", "date": "2024"},
                score=0.78,
                source="web_search"
            )
        ]
        
        return web_results
    
    def _update_avg_response_time(self, processing_time: float):
        """Update average response time metric"""
        current_avg = self.metrics["avg_response_time"]
        total_searches = self.metrics["total_searches"]
        
        self.metrics["avg_response_time"] = ((current_avg * (total_searches - 1)) + processing_time) / total_searches
    
    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics"""
        cache_stats = self.cache.get_stats()
        
        return {
            **self.metrics,
            "cache_hit_rate": self.metrics["cache_hits"] / max(self.metrics["total_searches"], 1),
            "local_search_rate": self.metrics["local_searches"] / max(self.metrics["total_searches"], 1),
            "cache_stats": cache_stats
        }

def create_performance_dashboard(search_engine: EnhancedSearchEngine) -> Dict:
    """Create performance visualization data"""
    metrics = search_engine.get_performance_metrics()
    
    # Create charts data
    route_distribution = {
        "Local Search": metrics["local_searches"],
        "Web Search": metrics["web_searches"],
        "Cache Hits": metrics["cache_hits"]
    }
    
    return {
        "metrics": metrics,
        "route_distribution": route_distribution,
        "search_history": search_engine.search_history[-10:]  # Last 10 searches
    }

def main():
    """Enhanced Streamlit application"""
    st.set_page_config(
        page_title="OnlyCFO Financial Search Engine",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .search-result {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📊 OnlyCFO Financial Search Engine")
    st.markdown("**Semantic search engine with 2024 GTM benchmarks and financial analysis**")
    
    # Initialize search engine
    if 'search_engine' not in st.session_state:
        with st.spinner("🚀 Initializing financial search engine..."):
            st.session_state.search_engine = EnhancedSearchEngine()
            st.session_state.search_engine.initialize_with_onlycfo_data()
        
        st.success("✅ Search engine ready with OnlyCFO 2024 benchmarks!")
    
    # Sidebar configuration and metrics
    with st.sidebar:
        st.header("⚙️ Configuration")
        allow_web_search = st.checkbox("🌐 Allow Web Search", value=True)
        use_cache = st.checkbox("💾 Use Semantic Cache", value=True)
        
        st.header("📈 Performance Metrics")
        metrics = st.session_state.search_engine.get_performance_metrics()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Searches", metrics["total_searches"])
            st.metric("Cache Hits", metrics["cache_hits"])
        with col2:
            st.metric("Local Searches", metrics["local_searches"])
            st.metric("Web Searches", metrics["web_searches"])
        
        st.metric("Cache Hit Rate", f"{metrics['cache_hit_rate']:.1%}")
        st.metric("Avg Response Time", f"{metrics['avg_response_time']:.2f}s")
        
        # Cache statistics
        st.header("💾 Cache Statistics")
        cache_stats = metrics["cache_stats"]
        st.metric("Cache Entries", cache_stats["total_entries"])
        st.metric("Total Cache Hits", cache_stats["total_hits"])
        st.metric("Cache Size", f"{cache_stats['cache_size_mb']:.1f} MB")
        
        if st.button("🗑️ Clear Cache"):
            st.session_state.search_engine.cache.cache = []
            st.session_state.search_engine.cache.save_cache()
            st.success("Cache cleared!")
            st.experimental_rerun()
    
    # Main search interface
    st.subheader("🔍 Financial Benchmarks Search")
    
    # Sample queries
    st.markdown("**💡 Try these sample queries:**")
    sample_queries = [
        "What are the ARR growth trends for 2024?",
        "How has NRR changed since 2021?",
        "What's causing CAC ratios to increase?",
        "Why are startups struggling more than large companies?",
        "What are the benchmarking best practices?",
        "How has sales attainment changed?"
    ]
    
    cols = st.columns(3)
    for i, query in enumerate(sample_queries):
        with cols[i % 3]:
            if st.button(f"📊 {query}", key=f"sample_{i}"):
                st.session_state.search_query = query
    
    # Search input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "Enter your financial analysis question:",
            placeholder="e.g., What are the key SaaS benchmarks for 2024?",
            key="search_query",
            value=st.session_state.get("search_query", "")
        )
    
    with col2:
        search_button = st.button("🚀 Search", type="primary", use_container_width=True)
    
    # Perform search
    if search_button and query:
        with st.spinner("🔍 Analyzing financial data..."):
            result = st.session_state.search_engine.search(
                query=query,
                allow_web_search=allow_web_search,
                use_cache=use_cache
            )
        
        # Display results
        st.header("📊 Analysis Results")
        
        # Performance metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            route_emoji = "💾" if result["cache_hit"] else ("🌐" if result["route_taken"] == "web" else "📁")
            st.metric("Route", f"{route_emoji} {result['route_taken'].title()}")
        with col2:
            st.metric("Response Time", f"{result['processing_time']:.2f}s")
        with col3:
            st.metric("Cache Hit", "✅" if result["cache_hit"] else "❌")
        with col4:
            st.metric("Sources Found", len(result["supporting_documents"]))
        with col5:
            confidence = np.mean([doc.score for doc in result["supporting_documents"]]) if result["supporting_documents"] else 0
            st.metric("Avg Confidence", f"{confidence:.2f}")
        
        # Routing reasoning
        if "routing_reasoning" in result and not result["cache_hit"]:
            reasoning = result["routing_reasoning"]
            st.info(f"**Routing Decision:** {reasoning['route_reason']} "
                   f"(Financial: {reasoning.get('financial_score', 0)}, "
                   f"Web: {reasoning.get('web_score', 0)})")
        
        # Display response
        st.subheader("💡 Financial Analysis")
        st.markdown(f"<div class='search-result'>{result['response']}</div>", unsafe_allow_html=True)
        
        # Display supporting documents
        st.subheader("📋 Supporting Evidence")
        for i, doc in enumerate(result["supporting_documents"], 1):
            with st.expander(f"📄 Source {i}: {doc.metadata.get('section', 'Unknown Section')} (Relevance: {doc.score:.3f})"):
                
                # Document metadata
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Section:** {doc.metadata.get('section', 'N/A')}")
                    st.write(f"**Source:** {doc.source}")
                    st.write(f"**Metric:** {doc.metadata.get('metric', 'N/A')}")
                with col2:
                    st.write(f"**Trend:** {doc.metadata.get('trend', 'N/A')}")
                    st.write(f"**Year:** {doc.metadata.get('year', 'N/A')}")
                    st.write(f"**Data Source:** {doc.metadata.get('data_source', 'OnlyCFO')}")
                
                # Document content
                st.write("**Content:**")
                st.write(doc.content)
                
                # Key statistics if available
                if doc.metadata.get('key_stat'):
                    st.success(f"**Key Stat:** {doc.metadata['key_stat']}")
    
    # Performance Dashboard
    if st.session_state.search_engine.search_history:
        st.header("📈 Performance Dashboard")
        
        dashboard_data = create_performance_dashboard(st.session_state.search_engine)
        
        # Route distribution chart
        col1, col2 = st.columns(2)
        
        with col1:
            route_data = dashboard_data["route_distribution"]
            fig = px.pie(
                values=list(route_data.values()),
                names=list(route_data.keys()),
                title="Search Route Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Response time trend
            history = dashboard_data["search_history"]
            if len(history) > 1:
                times = [record["processing_time"] for record in history]
                fig = px.line(
                    x=list(range(len(times))),
                    y=times,
                    title="Response Time Trend",
                    labels={"x": "Search Number", "y": "Response Time (s)"}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Search history table
        st.subheader("🔍 Recent Search History")
        history_df = pd.DataFrame([
            {
                "Query": record["query"][:50] + "..." if len(record["query"]) > 50 else record["query"],
                "Route": record["route_taken"],
                "Cache Hit": "✅" if record["cache_hit"] else "❌",
                "Response Time": f"{record['processing_time']:.2f}s",
                "Sources": record["result_count"],
                "Time": record["timestamp"].strftime("%H:%M:%S")
            }
            for record in st.session_state.search_engine.search_history[-10:]
        ])
        
        st.dataframe(history_df, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
