"""
RAG Caching Layer with Redis

Implements intelligent caching for RAG queries to:
- Reduce database load
- Improve response times
- Lower embedding API costs
- Implement LRU eviction

Cache Strategy:
- Cache key: hash(query text + k + filters)
- TTL: 1 hour for clinical queries
- LRU eviction when memory limit reached
"""

import logging
import hashlib
import json
from typing import List, Dict, Optional
from datetime import timedelta

try:
    import redis
    from redis import Redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    Redis = None

from medical_ai_agent.config import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    REDIS_PASSWORD,
    REDIS_SSL
)

logger = logging.getLogger(__name__)


class RAGCache:
    """Cache layer for RAG query results using Redis."""
    
    # Cache configuration
    DEFAULT_TTL = 3600  # 1 hour
    MAX_CACHE_SIZE_MB = 100  # 100MB max cache size
    KEY_PREFIX = "rag:query:"
    
    def __init__(
        self,
        host: str = None,
        port: int = None,
        db: int = None,
        password: str = None,
        ssl: bool = None,
        enabled: bool = True
    ):
        """
        Initialize RAG cache.
        
        Args:
            host: Redis host
            port: Redis port
            db: Redis database number
            password: Redis password (optional)
            ssl: Use SSL connection
            enabled: Enable/disable caching
        """
        self.enabled = enabled and REDIS_AVAILABLE
        self.client: Optional[Redis] = None
        
        if not REDIS_AVAILABLE:
            logger.warning("Redis not installed. Install with: pip install redis")
            self.enabled = False
            return
        
        if not self.enabled:
            logger.info("RAG caching is disabled")
            return
        
        # Use provided config or defaults from config.py
        self.host = host or REDIS_HOST
        self.port = port or REDIS_PORT
        self.db = db or REDIS_DB
        self.password = password or REDIS_PASSWORD
        self.ssl = ssl if ssl is not None else REDIS_SSL
        
        try:
            self.client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password if self.password else None,
                ssl=self.ssl,
                decode_responses=True,  # Return strings instead of bytes
                socket_timeout=5,
                socket_connect_timeout=5
            )
            
            # Test connection
            self.client.ping()
            logger.info(f"✓ Redis cache connected: {self.host}:{self.port}")
            
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self.enabled = False
            self.client = None
    
    def _generate_cache_key(
        self,
        query: str,
        k: int = 3,
        filters: Dict = None
    ) -> str:
        """
        Generate cache key from query parameters.
        
        Args:
            query: Query text
            k: Number of results
            filters: Additional filters
        
        Returns:
            Cache key string
        """
        # Create deterministic string from parameters
        key_data = {
            "query": query.strip().lower(),
            "k": k,
            "filters": filters or {}
        }
        
        # Hash for compact key
        key_json = json.dumps(key_data, sort_keys=True)
        key_hash = hashlib.sha256(key_json.encode()).hexdigest()[:16]
        
        return f"{self.KEY_PREFIX}{key_hash}"
    
    def get(
        self,
        query: str,
        k: int = 3,
        filters: Dict = None
    ) -> Optional[List[Dict]]:
        """
        Retrieve cached RAG results.
        
        Args:
            query: Query text
            k: Number of results
            filters: Additional filters
        
        Returns:
            Cached results if found, None otherwise
        """
        if not self.enabled or not self.client:
            return None
        
        try:
            cache_key = self._generate_cache_key(query, k, filters)
            cached_data = self.client.get(cache_key)
            
            if cached_data:
                logger.info(f"✓ Cache HIT for query: {query[:50]}...")
                return json.loads(cached_data)
            else:
                logger.info(f"✗ Cache MISS for query: {query[:50]}...")
                return None
                
        except Exception as e:
            logger.error(f"Cache retrieval error: {e}")
            return None
    
    def set(
        self,
        query: str,
        results: List[Dict],
        k: int = 3,
        filters: Dict = None,
        ttl: int = None
    ) -> bool:
        """
        Store RAG results in cache.
        
        Args:
            query: Query text
            results: Query results to cache
            k: Number of results
            filters: Additional filters
            ttl: Time-to-live in seconds (default: 1 hour)
        
        Returns:
            True if cached successfully
        """
        if not self.enabled or not self.client:
            return False
        
        try:
            cache_key = self._generate_cache_key(query, k, filters)
            results_json = json.dumps(results)
            
            # Set with TTL
            self.client.setex(
                cache_key,
                ttl or self.DEFAULT_TTL,
                results_json
            )
            
            logger.info(f"✓ Cached results for query: {query[:50]}...")
            return True
            
        except Exception as e:
            logger.error(f"Cache storage error: {e}")
            return False
    
    def invalidate(
        self,
        query: str = None,
        k: int = None,
        filters: Dict = None,
        pattern: str = None
    ) -> int:
        """
        Invalidate cache entries.
        
        Args:
            query: Specific query to invalidate
            k: Number of results (for specific query)
            filters: Filters (for specific query)
            pattern: Pattern to match multiple keys (e.g., "rag:query:*")
        
        Returns:
            Number of keys deleted
        """
        if not self.enabled or not self.client:
            return 0
        
        try:
            if query:
                # Invalidate specific query
                cache_key = self._generate_cache_key(query, k or 3, filters)
                deleted = self.client.delete(cache_key)
                logger.info(f"Invalidated cache for query: {query[:50]}...")
                return deleted
            
            elif pattern:
                # Invalidate pattern match
                keys = self.client.keys(pattern)
                if keys:
                    deleted = self.client.delete(*keys)
                    logger.info(f"Invalidated {deleted} cache entries matching: {pattern}")
                    return deleted
                return 0
            
            else:
                # Clear all RAG cache
                keys = self.client.keys(f"{self.KEY_PREFIX}*")
                if keys:
                    deleted = self.client.delete(*keys)
                    logger.info(f"Cleared {deleted} RAG cache entries")
                    return deleted
                return 0
                
        except Exception as e:
            logger.error(f"Cache invalidation error: {e}")
            return 0
    
    def get_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dict with cache stats
        """
        if not self.enabled or not self.client:
            return {"enabled": False}
        
        try:
            info = self.client.info("stats")
            keys = len(self.client.keys(f"{self.KEY_PREFIX}*"))
            
            return {
                "enabled": True,
                "total_keys": keys,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": (
                    info.get("keyspace_hits", 0) / 
                    max(info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0), 1)
                ) * 100
            }
            
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {"enabled": True, "error": str(e)}
    
    def health_check(self) -> bool:
        """Check if cache is healthy."""
        if not self.enabled or not self.client:
            return False
        
        try:
            return self.client.ping()
        except:
            return False


# Singleton instance
_rag_cache = None

def get_rag_cache(enabled: bool = True) -> RAGCache:
    """Get or create RAG cache singleton."""
    global _rag_cache
    if _rag_cache is None:
        _rag_cache = RAGCache(enabled=enabled)
    return _rag_cache
