import uuid
from sqlalchemy import BigInteger, Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, JSON, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import relationship

try:
    from pgvector.sqlalchemy import Vector
except ImportError:
    Vector = None

from app.database import Base


ADMIN_ROLE = "admin"
USER_ROLE = "user"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(120), unique=True, nullable=True)
    full_name = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    role = Column(String(20), default=USER_ROLE, server_default=USER_ROLE, nullable=False)
    password_hash = Column(String(255), nullable=True)  # None until the person sets a password
    failed_logins = Column(Integer, default=0, server_default="0", nullable=False)  # wrong passwords in a row
    locked_until = Column(DateTime(timezone=True), nullable=True)
    gateway_key_encrypted = Column(Text, nullable=True)  # the AI key their calls run on (services/gateway_keys.py)
    gateway_key_last4 = Column(String(4), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    conversations = relationship(
        "Conversation",
        back_populates="user",
        cascade="all, delete-orphan",
        order_by="desc(Conversation.updated_at)",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class LoginSession(Base):
    """One logged-in browser. Only a hash of its session code is stored, so a copy of the table logs nobody in."""

    __tablename__ = "login_sessions"

    token_hash = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False, default="New Chat")
    is_archived = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        index=True,
    )

    session_state = Column(JSON, default=dict, nullable=True)

    user = relationship("User", back_populates="conversations")
    messages = relationship(
        "ChatMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "is_archived": self.is_archived,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "message_count": len(self.messages) if self.messages is not None else 0,
            "session_state": self.session_state or {},
        }


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    conversation_id = Column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True)
    role = Column(String(20), nullable=False)  # 'user', 'assistant', 'system'
    content = Column(Text, nullable=False)
    sources = Column(JSON, nullable=True)  # List of source objects/citations
    token_count = Column(Integer, nullable=True)
    is_error = Column(Boolean, default=False, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    conversation = relationship("Conversation", back_populates="messages")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
            "role": self.role,
            "content": self.content,
            "sources": self.sources or [],
            "token_count": self.token_count,
            "is_error": self.is_error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ResearchRun(Base):
    """One finished research run: the agent outputs its report was built from (services/research_run_store.py)."""

    __tablename__ = "research_runs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    conversation_id = Column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    message_id = Column(String(36), ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=False, index=True)
    ticker = Column(String(10), nullable=False)
    company_name = Column(String(255), nullable=False)
    fiscal_year = Column(Integer, nullable=False)
    route = Column(String(32), nullable=False)  # the report type, a key of pipeline/routes.py ROUTES
    valuation_overrides = Column(JSON, nullable=False, default=dict)  # the user's own WACC, growth, beta or price
    output_keys = Column(JSON, nullable=False, default=list)  # which outputs the run produced
    # JSON, not JSONB: JSONB reorders keys, and the order of the audit's field provenance decides which statement
    # table a citation lists first.
    outputs = Column(JSON, nullable=False)
    prose_slots = Column(JSON, nullable=False, default=dict)  # the report's model-written prose, in fact-slot form
    notes = Column(JSON, nullable=False, default=list)  # what the run skipped, failed or applied
    grounding = Column(JSON, nullable=True)  # what the checks removed (pipeline/grounding.py); null on older runs
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (Index("idx_runs_user_ticker_created", "user_id", "ticker", "created_at"),)


class AiCall(Base):
    """One AI call and its cost (services/ai_usage.py); a failed one has an `error` and no cost. It outlives the chat it was made in: a person who deletes
    a chat does not get its cost back."""

    __tablename__ = "ai_calls"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    purpose = Column(String(20), nullable=False)  # 'chat', 'upload' or 'test'
    turn_id = Column(String(36), nullable=False, index=True)  # all calls of one chat message or one upload
    conversation_id = Column(String(36), nullable=True)  # no foreign key: the chat may be deleted
    route = Column(String(32), nullable=True)  # the report type, a key of pipeline/routes.py ROUTES, or 'conversational'
    ticker = Column(String(10), nullable=True)
    agent = Column(String(50), nullable=True)
    model = Column(String(100), nullable=False)
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    cost_usd = Column(Numeric(16, 10), nullable=True)  # as the gateway stated it; null when it stated none
    duration_ms = Column(Integer, nullable=True)  # null on older calls
    error = Column(Text, nullable=True)  # why the call failed; null for an answered one
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (Index("idx_ai_calls_user_created", "user_id", "created_at"),)


class AiCallText(Base):
    """What one AI call of a chat sent and got back (services/ai_texts.py); deleted after 30 days, or with the message that
    caused it."""

    __tablename__ = "ai_call_texts"

    call_id = Column(String(36), ForeignKey("ai_calls.id", ondelete="CASCADE"), primary_key=True)
    message_id = Column(String(36), ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=False, index=True)
    prompt = Column(Text, nullable=False)
    reply = Column(Text, nullable=True)  # null for a failed call and for an embedding
    created_at = Column(DateTime(timezone=True), nullable=False, index=True)


class ActivityRun(Base):
    """One chat message or upload, from its start on (services/run_activity.py). `turn_id` is also on its AI calls and its
    log lines. The question itself is not copied here: it goes when the person deletes the chat."""

    __tablename__ = "activity_runs"

    turn_id = Column(String(36), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    purpose = Column(String(20), nullable=False)  # 'chat' or 'upload'
    conversation_id = Column(String(36), nullable=True)  # no foreign key: the chat may be deleted
    message_id = Column(String(36), nullable=True)  # the person's own message; no foreign key either
    file_name = Column(String(255), nullable=True)  # of an upload
    route = Column(String(32), nullable=True)  # as on AiCall
    ticker = Column(String(10), nullable=True)
    status = Column(String(20), nullable=False, index=True)  # running, finished, failed, stopped, interrupted
    message = Column(Text, nullable=True)  # why it failed
    warnings = Column(Integer, nullable=False, default=0)  # logged outside the steps; each step has its own
    started_at = Column(DateTime(timezone=True), nullable=False, index=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)  # null while running, and when interrupted


class ActivityStep(Base):
    """One agent's work in a run."""

    __tablename__ = "activity_steps"

    id = Column(Integer, primary_key=True)
    turn_id = Column(String(36), ForeignKey("activity_runs.turn_id", ondelete="CASCADE"), nullable=False, index=True)
    agent = Column(String(50), nullable=False)
    status = Column(String(20), nullable=False)  # running, finished, skipped, failed, interrupted
    message = Column(Text, nullable=True)  # why it was skipped or failed
    warnings = Column(Integer, nullable=False, default=0)
    started_at = Column(DateTime(timezone=True), nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=True)


class ActivityStepData(Base):
    """What an agent received and passed on in a chat (services/run_activity.py); deleted with the message that caused it."""

    __tablename__ = "activity_step_data"

    step_id = Column(Integer, ForeignKey("activity_steps.id", ondelete="CASCADE"), primary_key=True)
    message_id = Column(String(36), ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=False, index=True)
    received = Column(JSON, nullable=False)  # `about`: one line; `outputs`: the other agents' results, by their output key
    result = Column(JSON, nullable=True)  # null when the agent failed, was skipped, or wrote the answer itself


class AppLog(Base):
    """One warning or error the app logged (services/app_log.py); deleted after 30 days."""

    __tablename__ = "app_logs"

    id = Column(Integer, primary_key=True)
    at = Column(DateTime(timezone=True), nullable=False, index=True)
    level = Column(String(10), nullable=False)
    logger = Column(String(120), nullable=False)
    message = Column(Text, nullable=False)
    trace = Column(Text, nullable=True)
    user_id = Column(Integer, nullable=True)  # no foreign key: a line must be saved whatever happened to the person
    turn_id = Column(String(36), nullable=True, index=True)
    agent = Column(String(50), nullable=True)


class CreditEntry(Base):
    """Dollars the admin added for a person, or took back with a minus amount (services/credit_service.py)."""

    __tablename__ = "credit_entries"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    amount_usd = Column(Numeric(10, 2), nullable=False)
    note = Column(String(200), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    def to_dict(self) -> dict:
        return {"id": self.id, "amount_usd": float(self.amount_usd), "note": self.note,
                "created_at": self.created_at.isoformat()}


# Filing type the research agents analyze. Ingestion can also store other forms (e.g. 10-Q) for the
# same ticker/year, so every agent-facing retrieval scopes to this type explicitly.
ANNUAL_REPORT_FILING_TYPE = "10-K"


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    ticker = Column(String(10), nullable=False, index=True)  # e.g. AAPL, TSLA
    company_name = Column(String(255), nullable=False)  # e.g. Apple Inc., Tesla, Inc.
    filing_type = Column(String(20), nullable=False, default="10-K")  # 10-K, 10-Q
    fiscal_year = Column(Integer, nullable=False, index=True)  # e.g. 2025
    period_end_date = Column(String(20), nullable=True)  # e.g. 2025-09-27
    source_filename = Column(String(255), nullable=False)  # e.g. aapl-20250927.htm
    total_chunks = Column(Integer, default=0, nullable=False)
    # "headings": items found by their "Item N" headings; "index": placed from the filing's own index and page
    # numbers (integrated-report layouts), so item boundaries are a best guess.
    sections_located_by = Column(String(20), nullable=False, default="headings", server_default="headings")
    accession = Column(String(32), nullable=True)  # the SEC accession number, e.g. 0000320193-25-000079
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    facts = relationship("FilingFact", cascade="all, delete-orphan", passive_deletes=True)
    line_names = relationship("FilingLineName", cascade="all, delete-orphan", passive_deletes=True)
    linkbase_arcs = relationship("FilingLinkbaseArc", cascade="all, delete-orphan", passive_deletes=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "ticker": self.ticker,
            "company_name": self.company_name,
            "filing_type": self.filing_type,
            "fiscal_year": self.fiscal_year,
            "period_end_date": self.period_end_date,
            "source_filename": self.source_filename,
            "total_chunks": self.total_chunks,
            "sections_located_by": self.sections_located_by,
            "accession": self.accession,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    part = Column(String(20), nullable=True, index=True)  # 'PART I', 'PART II'
    item = Column(String(20), nullable=True, index=True)  # 'Item 1A', 'Item 7', 'Item 8'
    sub_section = Column(Text, nullable=True)
    breadcrumb = Column(Text, nullable=False)
    chunk_type = Column(String(20), nullable=False, index=True)  # 'narrative', 'table'
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)  # Clean markdown or text for LLM
    metadata_ = Column("metadata", JSONB, nullable=True)  # Structural metadata, dimensions, units
    content_tsv = Column(TSVECTOR, nullable=True)  # For full-text search
    embedding = Column(Vector(1536) if Vector is not None else Text, nullable=True)  # Vector embedding
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("idx_chunks_doc_item", "document_id", "item"),
        Index("idx_chunks_tsv", "content_tsv", postgresql_using="gin"),
        Index("idx_chunks_embedding_hnsw", "embedding", postgresql_using="hnsw", postgresql_with={"m": 16, "ef_construction": 64}, postgresql_ops={"embedding": "vector_cosine_ops"}) if Vector is not None else Index("idx_chunks_doc_idx", "document_id", "chunk_index"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "document_id": self.document_id,
            "part": self.part,
            "item": self.item,
            "sub_section": self.sub_section,
            "breadcrumb": self.breadcrumb,
            "chunk_type": self.chunk_type,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "metadata": self.metadata_ or {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class FilingFact(Base):
    """One iXBRL-tagged number of a filing (app/services/ingestion/ixbrl_facts.py), with where it is printed."""

    __tablename__ = "filing_facts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_id = Column(String(36), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True, index=True)
    concept = Column(Text, nullable=False)  # with its prefix, e.g. us-gaap:Revenues
    context_id = Column(Text, nullable=False)
    period_start = Column(String(10), nullable=True)  # None for an instant
    period_end = Column(String(10), nullable=True)
    dimensions = Column(JSONB, nullable=False, default=dict)  # axis -> member; {} for none
    unit = Column(Text, nullable=False, default="")  # measure, "iso4217:USD/xbrli:shares" for a ratio
    value = Column(Float, nullable=True)  # scaled and signed; None when nil or unreadable
    decimals = Column(Integer, nullable=True)
    scale = Column(Integer, nullable=False, default=0)
    negated = Column(Boolean, nullable=False, default=False)
    text = Column(Text, nullable=False, default="")  # as printed
    fact_format = Column(String(64), nullable=False, default="")
    fact_id = Column(Text, nullable=False, default="")  # filer-made ids can run to hundreds of characters
    hidden = Column(Boolean, nullable=False, default=False)  # ix:hidden: tagged, not printed
    nil = Column(Boolean, nullable=False, default=False)
    unreadable = Column(Boolean, nullable=False, default=False)  # a display format the reader does not know
    table_index = Column(Integer, nullable=True)  # position of its table in the parsed filing; None outside a table
    row_label = Column(Text, nullable=False, default="")  # the printed label of its table row

    __table_args__ = (Index("idx_facts_doc_concept", "document_id", "concept"),)


class FilingLineName(Base):
    """The balance-sheet line a filing names, in tagged text, as the one that holds an amount (`concept`)."""

    __tablename__ = "filing_line_names"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    concept = Column(Text, nullable=False)  # the amount, e.g. us-gaap:FinanceLeaseLiabilityCurrent
    period_end = Column(String(10), nullable=False)
    dimensions = Column(JSONB, nullable=False, default=dict)  # axis -> member; {} for none
    line = Column(Text, nullable=False)  # the line's concept without its prefix, e.g. ShortTermBorrowings


class FilingLinkbaseArc(Base):
    """One link of a filing's calculation or presentation linkbase: how its concepts add up and are laid out."""

    __tablename__ = "filing_linkbase_arcs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    kind = Column(String(16), nullable=False)  # calculation | presentation
    role = Column(Text, nullable=False)  # the statement or note the link belongs to (role URI)
    parent_concept = Column(Text, nullable=False)
    child_concept = Column(Text, nullable=False)
    order = Column(Float, nullable=True)
    weight = Column(Float, nullable=True)  # calculation: +1 adds, -1 subtracts
    preferred_label = Column(Text, nullable=True)  # presentation: e.g. the total or negated label role

    __table_args__ = (Index("idx_arcs_doc_kind", "document_id", "kind"),)
