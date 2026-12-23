from alembic import context
from sqlalchemy import create_engine

from rag_legislativo.config.settings import Settings
from rag_legislativo.db.models import Base

engine = create_engine(Settings().postgres_url)

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
