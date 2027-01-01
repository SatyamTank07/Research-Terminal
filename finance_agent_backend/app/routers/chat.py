from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.routers.auth import current_user
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ai_usage import CHAT
from app.services.chat_service import process_chat, stream_chat_service
from app.services.gateway_keys import GatewayKeyError, open_account

router = APIRouter(tags=["Chat"])


@router.post("/chat", responses={200: {"model": ChatResponse, "description": "Chat response JSON or text/event-stream"}})
def chat(request: ChatRequest, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Unified chat endpoint supporting both real-time SSE streaming (stream=True) and synchronous JSON (stream=False)."""
    try:
        account = open_account(db, user, CHAT)
    except GatewayKeyError as error:
        raise HTTPException(status_code=403, detail=str(error))

    if request.stream:
        return StreamingResponse(
            stream_chat_service(request=request, user=user, db=db, account=account),
            media_type="text/event-stream",
        )

    return process_chat(request=request, user=user, db=db, account=account)
