from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text

from rag_legislativo.config.settings import Settings


def check_postgres(settings: Settings) -> None:
    engine = create_engine(settings.postgres_url, connect_args={"connect_timeout": 5})
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def check_qdrant(settings: Settings) -> None:
    client = QdrantClient(url=settings.qdrant_url, timeout=5, check_compatibility=False)
    client.get_collections()
