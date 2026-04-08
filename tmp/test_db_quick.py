"""Quick test to check DB connection and vector search."""
import asyncio
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from medical_ai_agent.database import init_db_pool, close_db_pool, get_db_connection
from langchain_google_vertexai import VertexAIEmbeddings

async def test():
    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            count = await conn.fetchval("SELECT COUNT(*) FROM aiims_guidelines")
            print(f"Row count: {count}")

            # Test vector search with distance using numpy array
            emb = VertexAIEmbeddings(model_name="text-embedding-004")
            vec = emb.embed_query("diabetes treatment")
            vec_np = np.array(vec, dtype=np.float32)
            
            results = await conn.fetch(
                "SELECT LEFT(content, 80) as snippet, embedding <=> $1 as dist FROM aiims_guidelines ORDER BY embedding <=> $1 LIMIT 3",
                vec_np
            )
            for i, r in enumerate(results):
                print(f"Match {i+1}: dist={float(r['dist']):.4f} | {r['snippet']}")
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        await close_db_pool()

if __name__ == "__main__":
    asyncio.run(test())
