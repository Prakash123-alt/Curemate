import logging
from neo4j import GraphDatabase, AsyncGraphDatabase
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

class Neo4jConnection:
    def __init__(self):
        self.uri = config.NEO4J_URI
        self.username = config.NEO4J_USERNAME
        self.password = config.NEO4J_PASSWORD
        self.driver = None
        self.async_driver = None
        
        if not self.uri or not self.password:
            logger.warning("Neo4j URl or Password not found in configuration.")

    def connect(self):
        """Initialize synchronous driver."""
        if not self.driver and self.uri and self.password:
            try:
                self.driver = GraphDatabase.driver(
                    self.uri, 
                    auth=(self.username, self.password)
                )
                logger.info("Connected to Neo4j successfully (Sync).")
            except Exception as e:
                logger.error(f"Failed to connect to Neo4j: {e}")
                raise e
        return self.driver

    async def connect_async(self):
        """Initialize asynchronous driver."""
        if not self.async_driver and self.uri and self.password:
            try:
                self.async_driver = AsyncGraphDatabase.driver(
                    self.uri, 
                    auth=(self.username, self.password)
                )
                logger.info("Connected to Neo4j successfully (Async).")
            except Exception as e:
                logger.error(f"Failed to connect to Neo4j (Async): {e}")
                raise e
        return self.async_driver

    def close(self):
        """Close synchronous driver."""
        if self.driver:
            self.driver.close()
            self.driver = None

    async def close_async(self):
        """Close asynchronous driver."""
        if self.async_driver:
            await self.async_driver.close()
            self.async_driver = None

    def initialize_schema(self):
        """Create constraints to ensure entity uniqueness."""
        if not self.driver:
            self.connect()
            
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Disease) REQUIRE d.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (dr:Drug) REQUIRE dr.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Symptom) REQUIRE s.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE",
        ]
        
        with self.driver.session() as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    logger.warning(f"Could not create constraint: {constraint}. Error: {e}")
                    
        logger.info("Neo4j schema constraints initialized.")

# Export a singleton instance
neo4j_db = Neo4jConnection()
