import logging
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings

logger = logging.getLogger("finance_agent.database")

# Create SQLAlchemy engine with pool_pre_ping for resilient connections
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that provides a database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_connection() -> dict:
    """Executes a simple query to verify PostgreSQL connectivity."""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1")).scalar()
            return {
                "status": "connected",
                "database": settings.database_url.split("@")[-1] if "@" in settings.database_url else "configured",
                "ping": result == 1,
            }
    except Exception as e:
        logger.error(f"PostgreSQL connection check failed: {e}")
        return {
            "status": "error",
            "error": str(e),
        }


def init_db():
    """Creates database tables, seeds the first user if there is none, and makes sure there is an admin."""
    import app.models as models

    logger.info("Ensuring pgvector extension is enabled...")
    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            conn.commit()
    except Exception as e:
        logger.warning(f"Could not enable vector extension automatically (may already exist or insufficient privileges): {e}")

    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)

    # Idempotent migration ensuring session_state column exists on existing PostgreSQL container instances
    try:
        with engine.connect() as conn:
            conn.execute(
                text("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS session_state JSON DEFAULT '{}'::json;")
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"Could not auto-add session_state column to conversations table (may already exist): {e}")

    # Idempotent migration: how each document's items were located (sec_parser / item_pages)
    try:
        with engine.connect() as conn:
            conn.execute(
                text("ALTER TABLE documents ADD COLUMN IF NOT EXISTS sections_located_by VARCHAR(20) NOT NULL DEFAULT 'headings';")
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"Could not auto-add sections_located_by column to documents table: {e}")

    # Idempotent migration: the SEC accession number of each filing (tagged-fact store, linkbase downloads)
    try:
        with engine.connect() as conn:
            conn.execute(text("ALTER TABLE documents ADD COLUMN IF NOT EXISTS accession VARCHAR(32);"))
            conn.commit()
    except Exception as e:
        logger.warning(f"Could not auto-add accession column to documents table: {e}")

    # Idempotent migration: what each saved run's checks removed
    try:
        with engine.connect() as conn:
            conn.execute(text("ALTER TABLE research_runs ADD COLUMN IF NOT EXISTS grounding JSON;"))
            conn.commit()
    except Exception as e:
        logger.warning(f"Could not auto-add grounding column to research_runs table: {e}")

    # Idempotent migration: how long each AI call took, and why it failed. Not caught: without them no call is saved.
    with engine.connect() as conn:
        conn.execute(text("ALTER TABLE ai_calls ADD COLUMN IF NOT EXISTS duration_ms INTEGER, "
                          "ADD COLUMN IF NOT EXISTS error TEXT;"))
        conn.commit()

    # Idempotent migration: login and AI key fields of each user. Not caught: without them nobody can log in.
    with engine.connect() as conn:
        conn.execute(text(
            "ALTER TABLE users "
            f"ADD COLUMN IF NOT EXISTS role VARCHAR(20) NOT NULL DEFAULT '{models.USER_ROLE}', "
            "ADD COLUMN IF NOT EXISTS password_hash VARCHAR(255), "
            "ADD COLUMN IF NOT EXISTS failed_logins INTEGER NOT NULL DEFAULT 0, "
            "ADD COLUMN IF NOT EXISTS locked_until TIMESTAMPTZ, "
            "ADD COLUMN IF NOT EXISTS gateway_key_encrypted TEXT, "
            "ADD COLUMN IF NOT EXISTS gateway_key_last4 VARCHAR(4);"
        ))
        conn.commit()

    db = SessionLocal()
    try:
        existing_user = db.query(models.User).order_by(models.User.id).first()
        if existing_user is None:
            username = settings.DEFAULT_USER_USERNAME
            email = settings.DEFAULT_USER_EMAIL
            full_name = settings.DEFAULT_USER_FULL_NAME

            logger.info(f"Creating the first user '{username}', the admin...")
            default_user = models.User(
                username=username,
                email=email,
                full_name=full_name,
                role=models.ADMIN_ROLE,
                is_active=True,
            )
            db.add(default_user)
            db.commit()
            db.refresh(default_user)
            logger.info(f"First user created with ID {default_user.id}.")
        elif db.query(models.User).filter(models.User.role == models.ADMIN_ROLE).first() is None:
            # Users from before logins existed: the first one owns the app.
            existing_user.role = models.ADMIN_ROLE
            db.commit()
            logger.info(f"User ID {existing_user.id} is now the admin.")
    except Exception as e:
        logger.error(f"Failed to initialize or seed database: {e}")
        db.rollback()
        raise e
    finally:
        db.close()
