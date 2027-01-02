import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.local import account
from app.local.frontend import serve_frontend
from app.routers import activity, admin, auth, chat, conversations, documents, health, usage, users
from app.services.ai_usage import require_accounts
from app.services.app_log import SavedLog, configure_logging
from app.services.run_activity import mark_interrupted

configure_logging(settings.LOCAL_LOG_FILE)
logger = logging.getLogger("finance_agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing database and the first user...")
    try:
        init_db()
    except Exception as e:
        logger.error(f"Error initializing database tables/seeding: {e}")
    saved_log = SavedLog()
    saved_log.start()
    mark_interrupted()
    require_accounts()
    yield
    require_accounts(False)
    saved_log.stop()


app = FastAPI(title="LangChain Agent API", lifespan=lifespan)

# Only our own frontend may call the API from a browser: the login cookie comes along with its requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(usage.router)
app.include_router(activity.router)
app.include_router(users.router)
app.include_router(conversations.router)
app.include_router(chat.router)
app.include_router(documents.router)

if settings.LOCAL_MODE:
    app.include_router(account.router)
    serve_frontend(app, settings.LOCAL_FRONTEND_DIR)
