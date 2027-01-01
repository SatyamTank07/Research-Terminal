from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ADMIN_ROLE, User
from app.routers.auth import current_user
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import process_chat, stream_chat_service

NO_CREDIT = "No credit on your account yet. Ask the admin to add some."

router = APIRouter(tags=["Chat"])


@router.post("/chat", responses={200: {"model": ChatResponse, "description": "Chat response JSON or text/event-stream"}})
def chat(request: ChatRequest, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Unified chat endpoint supporting both real-time SSE streaming (stream=True) and synchronous JSON (stream=False)."""
    # Every AI call is paid with the admin's gateway key, so nobody else can start one.
    if user.role != ADMIN_ROLE:
        raise HTTPException(status_code=403, detail=NO_CREDIT)

    if request.stream:
        return StreamingResponse(
            stream_chat_service(request=request, user=user, db=db),
            media_type="text/event-stream",
        )

    return process_chat(request=request, user=user, db=db)
