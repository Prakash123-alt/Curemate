"""
Unit Tests for RAG Caching Layer

Tests Redis cache integration, cache hit/miss, TTL, and invalidation.
"""

import pytest
import time
from unittest.mock import Mock, patch
from medical_ai_agent.rag_cache import RAGCache, get_rag_cache


@pytest.fixture
def mock_redis():
    """Create mock Redis client."""
    mock_client = Mock()
    mock_client.ping.return_value = True
    mock_client.get.return_value = None
    mock_client.setex.return_value = True
    mock_client.delete.return_value = 1
    mock_client.keys.return_value = []
    mock_client.info.return_value = {
        "keyspace_hits": 100,
        "keyspace_misses": 50
    }
    return mock_client


@pytest.fixture
def cache_with_mock(mock_redis):
    """Create RAG cache with mocked Redis."""
    with patch('medical_ai_agent.rag_cache.redis.Redis', return_value=mock_redis):
        cache = RAGCache(enabled=True)
        cache.client = mock_redis
        cache.enabled = True
        return cache


def test_cache_initialization_success(mock_redis):
    """Test successful cache initialization."""
    with patch('medical_ai_agent.rag_cache.redis.Redis', return_value=mock_redis):
        cache = RAGCache(enabled=True)
        assert cache.enabled is True
        mock_redis.ping.assert_called_once()


def test_cache_initialization_failure():
    """Test cache initialization with Redis unavailable."""
    with patch('medical_ai_agent.rag_cache.redis.Redis', side_effect=Exception("Connection failed")):
        cache = RAGCache(enabled=True)
        assert cache.enabled is False
        assert cache.client is None


def test_cache_disabled():
    """Test cache behavior when disabled."""
    cache = RAGCache(enabled=False)
    
    result = cache.get("test query")
    assert result is None
    
    success = cache.set("test query", [{"content": "test"}])
    assert success is False


def test_generate_cache_key(cache_with_mock):
    """Test cache key generation."""
    key1 = cache_with_mock._generate_cache_key("diabetes treatment", k=3)
    key2 = cache_with_mock._generate_cache_key("diabetes treatment", k=3)
    key3 = cache_with_mock._generate_cache_key("diabetes treatment", k=5)
    
    # Same query and k should produce same key
    assert key1 == key2
    
    # Different k should produce different key
    assert key1 != key3
    
    # Keys should have correct prefix
    assert key1.startswith("rag:query:")


def test_cache_miss(cache_with_mock, mock_redis):
    """Test cache miss scenario."""
    mock_redis.get.return_value = None
    
    result = cache_with_mock.get("diabetes treatment")
    
    assert result is None
    mock_redis.get.assert_called_once()


def test_cache_hit(cache_with_mock, mock_redis):
    """Test cache hit scenario."""
    cached_data = [
        {
            "content": "AIIMS guideline for diabetes",
            "metadata": {"source": "AIIMS_diabetes.pdf"}
        }
    ]
    
    import json
    mock_redis.get.return_value = json.dumps(cached_data)
    
    result = cache_with_mock.get("diabetes treatment")
    
    assert result is not None
    assert len(result) == 1
    assert result[0]["content"] == "AIIMS guideline for diabetes"


def test_cache_set(cache_with_mock, mock_redis):
    """Test storing data in cache."""
    results = [
        {
            "content": "AIIMS guideline for diabetes",
            "metadata": {"source": "AIIMS_diabetes.pdf"}
        }
    ]
    
    success = cache_with_mock.set("diabetes treatment", results, k=3, ttl=3600)
    
    assert success is True
    mock_redis.setex.assert_called_once()
    
    # Check TTL was set
    call_args = mock_redis.setex.call_args
    assert call_args[0][1] == 3600  # TTL argument


def test_cache_invalidate_specific_query(cache_with_mock, mock_redis):
    """Test invalidation of specific query."""
    deleted = cache_with_mock.invalidate(query="diabetes treatment", k=3)
    
    assert deleted == 1
    mock_redis.delete.assert_called_once()


def test_cache_invalidate_pattern(cache_with_mock, mock_redis):
    """Test invalidation by pattern matching."""
    mock_redis.keys.return_value = ["rag:query:abc123", "rag:query:def456"]
    mock_redis.delete.return_value = 2
    
    deleted = cache_with_mock.invalidate(pattern="rag:query:*")
    
    assert deleted == 2
    mock_redis.keys.assert_called_with("rag:query:*")
    mock_redis.delete.assert_called_once()


def test_cache_clear_all(cache_with_mock, mock_redis):
    """Test clearing all cache entries."""
    mock_redis.keys.return_value = ["rag:query:abc123", "rag:query:def456", "rag:query:ghi789"]
    mock_redis.delete.return_value = 3
    
    deleted = cache_with_mock.invalidate()
    
    assert deleted == 3
    mock_redis.keys.assert_called_with("rag:query:*")


def test_cache_stats(cache_with_mock, mock_redis):
    """Test cache statistics retrieval."""
    mock_redis.keys.return_value = ["key1", "key2", "key3"]
    mock_redis.info.return_value = {
        "keyspace_hits": 100,
        "keyspace_misses": 50
    }
    
    stats = cache_with_mock.get_stats()
    
    assert stats["enabled"] is True
    assert stats["total_keys"] == 3
    assert stats["hits"] == 100
    assert stats["misses"] == 50
    assert stats["hit_rate"] == pytest.approx(66.67, 0.1)


def test_cache_health_check(cache_with_mock, mock_redis):
    """Test cache health check."""
    mock_redis.ping.return_value = True
    assert cache_with_mock.health_check() is True
    
    mock_redis.ping.side_effect = Exception("Redis down")
    assert cache_with_mock.health_check() is False


def test_singleton_pattern():
    """Test that get_rag_cache returns singleton instance."""
    with patch('medical_ai_agent.rag_cache.RAGCache') as MockRAGCache:
        mock_instance = Mock()
        MockRAGCache.return_value = mock_instance
        
        # First call creates instance
        cache1 = get_rag_cache()
        
        # Second call returns same instance
        cache2 = get_rag_cache()
        
        # Should call RAGCache constructor only once
        assert MockRAGCache.call_count == 1


def test_cache_key_deterministic(cache_with_mock):
    """Test that cache keys are deterministic for same inputs."""
    # Same query with different whitespace/casing should produce same key
    key1 = cache_with_mock._generate_cache_key("Diabetes Treatment", k=3)
    key2 = cache_with_mock._generate_cache_key("diabetes treatment", k=3)
    key3 = cache_with_mock._generate_cache_key("  diabetes treatment  ", k=3)
    
    assert key1 == key2 == key3


def test_cache_with_filters(cache_with_mock):
    """Test cache key generation with filters."""
    filters1 = {"guideline_type": "AIIMS", "category": "diabetes"}
    filters2 = {"category": "diabetes", "guideline_type": "AIIMS"}  # Different order
    
    key1 = cache_with_mock._generate_cache_key("diabetes", k=3, filters=filters1)
    key2 = cache_with_mock._generate_cache_key("diabetes", k=3, filters=filters2)
    
    # Same filters in different order should produce same key
    assert key1 == key2


def test_cache_ttl_default(cache_with_mock, mock_redis):
    """Test default TTL is used when not specified."""
    results = [{"content": "test"}]
    
    cache_with_mock.set("test query", results, k=3)
    
    call_args = mock_redis.setex.call_args
    assert call_args[0][1] == cache_with_mock.DEFAULT_TTL


def test_cache_ttl_custom(cache_with_mock, mock_redis):
    """Test custom TTL is respected."""
    results = [{"content": "test"}]
    custom_ttl = 7200  # 2 hours
    
    cache_with_mock.set("test query", results, k=3, ttl=custom_ttl)
    
    call_args = mock_redis.setex.call_args
    assert call_args[0][1] == custom_ttl


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
