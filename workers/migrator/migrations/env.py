from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from card_db import Base, database_url

fileConfig(context.config.config_file_name)

if context.is_offline_mode():  # alembic upgrade head --sql: print the SQL without connecting
    context.configure(dialect_name="mysql", target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
