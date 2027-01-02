from fastapi import APIRouter, HTTPException
from app.database import check_db_connection

router = APIRouter(tags=["Health"])


@router.get("/")
def root():
    return {"message": "Agent API is running. Visit /docs for Swagger UI."}


@router.get("/health")
def health():
    """Up or down only: anyone can call it, so it names no host, database or error (the log has them)."""
    connected = check_db_connection().get("status") == "connected"
    return {
        "status": "healthy" if connected else "degraded",
        "agent": "ready",
        "database": {"status": "connected" if connected else "error"},
    }


@router.get("/db-status")
def db_status():
    if check_db_connection().get("status") != "connected":
        raise HTTPException(status_code=503, detail={"status": "error"})
    return {"status": "connected"}
