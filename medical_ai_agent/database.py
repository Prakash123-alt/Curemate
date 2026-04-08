import asyncpg
import logging
from typing import Optional
from contextlib import asynccontextmanager
from pgvector.asyncpg import register_vector
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

# Global connection pool
_pool: Optional[asyncpg.Pool] = None

async def _setup_connection(conn):
    """Setup function called for every new connection in the pool."""
    # Register pgvector type automatically for all connections
    await register_vector(conn)

async def init_db_pool():
    """Initializes the global asyncpg connection pool."""
    global _pool
    if _pool is None:
        try:
            logger.info("Initializing asyncpg connection pool...")
            _pool = await asyncpg.create_pool(
                dsn=config.PG_URI,
                min_size=1,
                max_size=10,
                command_timeout=60,
                setup=_setup_connection
            )
            logger.info("Asyncpg connection pool initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize asyncpg connection pool: {e}")
            raise

async def close_db_pool():
    """Closes the global asyncpg connection pool."""
    global _pool
    if _pool is not None:
        logger.info("Closing asyncpg connection pool...")
        await _pool.close()
        _pool = None
        logger.info("Asyncpg connection pool closed.")

@asynccontextmanager
async def get_db_connection():
    """
    Async context manager to acquire a connection from the pool.
    Usage:
        async with get_db_connection() as conn:
            await conn.fetch(...)
    """
    if _pool is None:
        # Fallback for scripts or situations where the pool isn't initialized 
        # (e.g. testing context without FastAPI lifespan)
        logger.warning("Database pool not initialized. Attempting ad-hoc connection.")
        conn = await asyncpg.connect(config.PG_URI)
        await _setup_connection(conn)
        try:
            yield conn
        finally:
            await conn.close()
    else:
        async with _pool.acquire() as connection:
            yield connection
