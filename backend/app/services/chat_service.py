import asyncio
import json
import logging
from contextlib import aclosing
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.agents.pipeline.orchestrator import MultiAgentOrchestrator
from app.agents.pipeline.contract import FilingSource
from app.agents.shared.citations import strip_markers
from app.config import settings
from app.models import ChatMessage, Conversation, User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ai_usage import AiAccount, charged_to
from app.services.langfuse_service import flush_langfuse, langfuse_trace_scope
from app.services.research_run_store import save_run
from app.services.run_activity import fail_run, finish_run, recorded_run

logger = logging.getLogger("finance_agent.services.chat")

# Langfuse trace name, tag and metadata value for every chat turn (one research pipeline serves them all).
AGENT_TYPE = "multi_agent"


def _filing_source(user: User) -> Optional[FilingSource]:
    """The local app gets a company's 10-Ks by itself, in its one user's name; a server only uses what was uploaded."""
    if not settings.LOCAL_MODE:
        return None
    from app.local.filings import LocalFilings

    return LocalFilings(settings.LOCAL_DATA_DIR, contact_email=user.email)


def _resolve_conversation(request: ChatRequest, user: User, db: Session) -> Conversation:
    """Helper to retrieve or initialize a conversation thread."""
    prompt_snippet = request.message.strip().replace("\n", " ")
    snippet_title = (
        (prompt_snippet[:38] + "...") if len(prompt_snippet) > 38 else (prompt_snippet or "New Chat")
    )

    conversation = None
    if request.conversation_id:
        conversation = (
            db.query(Conversation)
            .filter(
                Conversation.id == request.conversation_id,
                Conversation.user_id == user.id,
            )
            .first()
        )

    if not conversation:
        conversation = Conversation(
            user_id=user.id,
            title=snippet_title,
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    elif conversation.title in ("New Chat", "", None):
        conversation.title = snippet_title
        db.commit()

    return conversation


def _prepare_chat_turn(
    request: ChatRequest, user: User, db: Session
) -> Tuple[Conversation, ChatMessage, List[Dict[str, str]]]:
    """Resolves conversation, persists incoming user message, and constructs history payload."""
    conversation = _resolve_conversation(request=request, user=user, db=db)

    user_msg = ChatMessage(
        conversation_id=conversation.id,
        user_id=user.id,
        role="user",
        content=request.message,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    past_messages = (
        db.query(ChatMessage)
        .filter(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.id != user_msg.id,
        )
        .order_by(ChatMessage.created_at.desc())
        .limit(10)
        .all()
    )
    past_messages.reverse()

    return conversation, user_msg, _history_payload(past_messages, request.message)


def _history_payload(past_messages: List[Any], current_message: str) -> List[Dict[str, str]]:
    """Agent-facing history; report citation markers are UI-only and never go back to an LLM."""
    payload = [
        {"role": msg.role, "content": strip_markers(msg.content) if msg.role == "assistant" else msg.content}
        for msg in past_messages
        if msg.role in ("user", "assistant")
    ]
    payload.append({"role": "user", "content": current_message})
    return payload


def _finalize_assistant_turn(
    conversation: Conversation,
    user: User,
    content: str,
    sources: Optional[List[Dict[str, Any]]],
    updated_session_state: Optional[Dict[str, Any]],
    db: Session,
    is_error: bool = False,
) -> ChatMessage:
    """Persists assistant reply, updates conversation session state and timestamp."""
    assistant_msg = ChatMessage(
        conversation_id=conversation.id,
        user_id=user.id,
        role="assistant",
        content=content,
        sources=sources or [],
        is_error=is_error,
    )
    db.add(assistant_msg)
    if updated_session_state is not None:
        conversation.session_state = dict(updated_session_state)
        flag_modified(conversation, "session_state")
    conversation.updated_at = func.now()
    db.commit()
    db.refresh(assistant_msg)
    return assistant_msg


def _error_reply(account: AiAccount, error: str) -> str:
    """What the chat keeps of a failed turn; a refused key has a plain sentence of its own."""
    return account.refusal or f"Error communicating with agent: {error}"


def process_chat(request: ChatRequest, user: User, db: Session, account: AiAccount) -> ChatResponse:
    """Orchestrates conversation lookup/creation, message history, agent execution, and persistence. Its AI calls run on
    the account's key and are charged to it."""
    conversation, question, history_payload = _prepare_chat_turn(request=request, user=user, db=db)
    account.conversation_id, account.message_id = conversation.id, question.id
    with charged_to(account), recorded_run(account):
        return _answer_turn(conversation, history_payload, user, db, account)


def _answer_turn(
    conversation: Conversation, history_payload: List[Dict[str, str]], user: User, db: Session, account: AiAccount
) -> ChatResponse:
    trace_name = f"finance-agent:{AGENT_TYPE}"
    tags = ["finance-agent", AGENT_TYPE]
    metadata = {
        "conversation_id": str(conversation.id),
        "user_id": str(user.id),
        "username": getattr(user, "username", "finance_user"),
        "agent_type": AGENT_TYPE,
    }

    try:
        with langfuse_trace_scope(
            trace_name=trace_name,
            session_id=str(conversation.id),
            user_id=str(user.id),
            tags=tags,
            metadata=metadata,
        ) as callback:
            callbacks = [callback] if callback else None
            output = MultiAgentOrchestrator().run(
                history_payload,
                session_state=conversation.session_state,
                callbacks=callbacks,
                user_id=user.id,
                conversation_id=conversation.id,
                filing_source=_filing_source(user),
            )

            assistant_msg = _finalize_assistant_turn(
                conversation=conversation,
                user=user,
                content=output.content,
                sources=output.sources,
                updated_session_state=output.updated_session_state,
                db=db,
            )
            if output.research_run is not None:
                save_run(output.research_run, user.id, conversation.id, assistant_msg.id)

            return ChatResponse(
                response=output.content,
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                sources=output.sources,
            )
    except Exception as e:
        err_str = str(e)
        logger.exception("Error during chat agent execution")
        fail_run(account.refusal or err_str)
        try:
            _finalize_assistant_turn(
                conversation=conversation,
                user=user,
                content=_error_reply(account, err_str),
                sources=[],
                updated_session_state=None,
                db=db,
                is_error=True,
            )
        except Exception:
            pass
        raise HTTPException(status_code=402 if account.refusal else 500, detail=err_str)
    finally:
        flush_langfuse()


async def stream_chat_service(
    request: ChatRequest, user: User, db: Session, account: AiAccount
) -> AsyncIterator[str]:
    """Streams real-time intermediate node progress milestones, token deltas, and final response via SSE."""
    conversation, question, history_payload = _prepare_chat_turn(request=request, user=user, db=db)
    account.conversation_id, account.message_id = conversation.id, question.id
    with charged_to(account), recorded_run(account):
        # Closed here, and not whenever Python gets to it, when the browser leaves midway
        async with aclosing(_stream_turn(request, conversation, history_payload, user, db, account)) as events:
            async for event in events:
                yield event


async def _stream_turn(
    request: ChatRequest, conversation: Conversation, history_payload: List[Dict[str, str]], user: User, db: Session,
    account: AiAccount,
) -> AsyncIterator[str]:
    trace_name = f"finance-agent:stream:{AGENT_TYPE}"
    tags = ["finance-agent", "streaming", AGENT_TYPE]
    metadata = {
        "conversation_id": str(conversation.id),
        "user_id": str(user.id),
        "username": getattr(user, "username", "finance_user"),
        "agent_type": AGENT_TYPE,
    }

    try:
        with langfuse_trace_scope(
            trace_name=trace_name,
            session_id=str(conversation.id),
            user_id=str(user.id),
            tags=tags,
            metadata=metadata,
        ) as callback:
            callbacks = [callback] if callback else None
            async for event in MultiAgentOrchestrator().astream_run(
                user_query=request.message,
                messages=history_payload,
                session_state=conversation.session_state,
                callbacks=callbacks,
                user_id=user.id,
                conversation_id=conversation.id,
                filing_source=_filing_source(user),
            ):
                event_type = event.get("type")
                if event_type == "result":
                    response_content = event.get("response", "")
                    sources = event.get("sources", [])
                    updated_state = event.get("updated_session_state")

                    # If tokens were not streamed natively during node execution,
                    # stream response in word chunks to ensure token-by-token UI typing
                    if not event.get("tokens_streamed", False) and response_content:
                        words = response_content.split(" ")
                        chunk_size = 6
                        for i in range(0, len(words), chunk_size):
                            chunk_words = words[i : i + chunk_size]
                            chunk_text = " ".join(chunk_words)
                            if i + chunk_size < len(words):
                                chunk_text += " "
                            yield f"data: {json.dumps({'type': 'token', 'delta': chunk_text})}\n\n"
                            await asyncio.sleep(0.005)

                    assistant_msg = _finalize_assistant_turn(
                        conversation=conversation,
                        user=user,
                        content=response_content,
                        sources=sources,
                        updated_session_state=updated_state,
                        db=db,
                    )
                    # Saved before the last event, because a client that has its answer may close the stream.
                    if event.get("research_run") is not None:
                        await asyncio.to_thread(
                            save_run, event["research_run"], user.id, conversation.id, assistant_msg.id
                        )

                    finish_run()

                    payload = {
                        "type": "result",
                        "response": response_content,
                        "conversation_id": conversation.id,
                        "message_id": assistant_msg.id,
                        "sources": sources,
                        "final_report": event.get("final_report"),
                        "updated_session_state": updated_state,
                    }
                    yield f"data: {json.dumps(payload, default=str)}\n\n"
                elif event_type == "error":
                    error_msg = event.get("message") or "The research pipeline failed."
                    logger.error(f"Agent stream reported an error: {error_msg}")
                    fail_run(error_msg)
                    assistant_msg = _finalize_assistant_turn(
                        conversation=conversation,
                        user=user,
                        content=_error_reply(account, error_msg),
                        sources=[],
                        updated_session_state=None,
                        db=db,
                        is_error=True,
                    )
                    payload = {
                        "type": "error",
                        "message": error_msg,
                        "conversation_id": conversation.id,
                        "message_id": assistant_msg.id,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    return
                elif event_type == "token":
                    yield f"data: {json.dumps(event)}\n\n"
                else:
                    yield f"data: {json.dumps(event)}\n\n"

    except Exception as e:
        err_str = str(e)
        logger.exception("Error during stream chat execution")
        fail_run(account.refusal or err_str)
        try:
            _finalize_assistant_turn(
                conversation=conversation,
                user=user,
                content=_error_reply(account, err_str),
                sources=[],
                updated_session_state=None,
                db=db,
                is_error=True,
            )
        except Exception:
            pass
        yield f"data: {json.dumps({'type': 'error', 'message': err_str})}\n\n"
    finally:
        flush_langfuse()
