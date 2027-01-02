import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# True only in the `research-terminal` command, which runs the app on one person's computer. Never set it on a server.
# The local app takes no setting from a .env that happens to lie in a folder above it.
LOCAL_MODE = os.getenv("RESEARCH_TERMINAL_LOCAL", "false").strip().lower() == "true"
if not LOCAL_MODE:
    load_dotenv()


class Settings:
    PROJECT_NAME: str = "Research Terminal API"

    LOCAL_MODE: bool = LOCAL_MODE
    # The frontend the local app serves, built with `bun run build:local`
    LOCAL_FRONTEND_DIR: Path = Path(os.getenv("LOCAL_FRONTEND_DIR") or Path(__file__).resolve().parent / "local" / "web")
    LOCAL_DATA_DIR: Path = Path(os.getenv("LOCAL_DATA_DIR") or ".")  # the local app's own folder, set by the command
    LOCAL_LOG_FILE: str = os.getenv("LOCAL_LOG_FILE", "") if LOCAL_MODE else ""

    # API Keys (the AI gateway key and base URL are read per client by app/services/ai_gateway.py)
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # Langfuse Observability
    LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    LANGFUSE_BASE_URL: str = os.getenv("LANGFUSE_BASE_URL", os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))
    LANGFUSE_HOST: str = LANGFUSE_BASE_URL

    # PostgreSQL Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "")
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "postgres")
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "postgres")
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "research_terminal_db")

    # The first user, created in an empty database; it becomes the admin (scripts/manage_users.py set-admin)
    DEFAULT_USER_USERNAME: str = os.getenv("DEFAULT_USER_USERNAME", "finance_user")
    DEFAULT_USER_EMAIL: str = os.getenv("DEFAULT_USER_EMAIL", "user@financeagent.local")
    DEFAULT_USER_FULL_NAME: str = os.getenv("DEFAULT_USER_FULL_NAME", "Finance User")

    # Web addresses the frontend is served from (comma separated); browsers refuse API calls from any other site
    FRONTEND_ORIGINS: List[str] = [
        origin.strip().rstrip("/")
        for origin in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if origin.strip()
    ]

    # Login cookie: set to true wherever the app is served over https (a browser then never sends it unencrypted)
    SESSION_COOKIE_SECURE: bool = os.getenv("SESSION_COOKIE_SECURE", "false").strip().lower() == "true"

    # Encrypts the gateway keys stored per person (services/gateway_keys.py). Lost or changed: every key must be set again.
    GATEWAY_KEYS_SECRET: str = os.getenv("GATEWAY_KEYS_SECRET", "")

    # Valuation market assumptions (fallbacks when live data is unavailable)
    DEFAULT_RISK_FREE_RATE: float = float(os.getenv("DEFAULT_RISK_FREE_RATE", "0.042"))
    # Implied (forward-looking) ERP for the S&P 500 over the T-bond rate: Damodaran, July 1 2026 update (4.42%).
    # Refresh periodically; the source tag is shown in every WACC table.
    DEFAULT_EQUITY_RISK_PREMIUM: float = float(os.getenv("DEFAULT_EQUITY_RISK_PREMIUM", "0.044"))
    EQUITY_RISK_PREMIUM_SOURCE: str = os.getenv("EQUITY_RISK_PREMIUM_SOURCE", "damodaran_implied_sp500_2026-07")
    # Marginal tax rate (US federal 21% + average state) for the terminal value and the debt tax shield.
    DEFAULT_MARGINAL_TAX_RATE: float = float(os.getenv("DEFAULT_MARGINAL_TAX_RATE", "0.25"))
    DEFAULT_CREDIT_SPREAD: float = float(os.getenv("DEFAULT_CREDIT_SPREAD", "0.0125"))

    # Extraction confidence (layer 5) and decision (layer 6): calibrated on the eval key (evals/baselines/confidence.json)
    EXTRACTION_CONFIDENCE_MODEL: str = os.getenv("EXTRACTION_CONFIDENCE_MODEL", "typesafe-ai/jev-1.14.0")
    # Kept after the decision step's eval run: review switched no right pick to a wrong value.
    EXTRACTION_CONFIDENCE_CUTOFF: float = float(os.getenv("EXTRACTION_CONFIDENCE_CUTOFF", "0.95"))
    EXTRACTION_DECISION_MODEL: str = os.getenv("EXTRACTION_DECISION_MODEL", "deepseek/deepseek-v4.1-flash-1214")

    # The Auditor's judge (one-offs, corrections, restatements): chosen on the labelled one-offs (evals/audits), where it
    # names the event behind a cost; the default chat model called most yearly costs one-offs.
    AUDIT_JUDGE_MODEL: str = os.getenv("AUDIT_JUDGE_MODEL", "deepseek/deepseek-v4.1-flash-1214")

    @property
    def database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"


settings = Settings()
