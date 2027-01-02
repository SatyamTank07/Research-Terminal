# Research Terminal backend

The API and the research agents behind the [Research Terminal](../README.md): **FastAPI**, **LangGraph** and **PostgreSQL 16**
with pgvector, run with Docker Compose. AI calls go through Vercel AI Gateway.

---

## 📁 Structure

- [`app/main.py`](app/main.py): FastAPI application entrypoint, lifespan event, CORS configuration, and router setup.
- [`app/routers/`](app/routers/): Modular HTTP endpoints (`chat.py`, `conversations.py`, `health.py`, `users.py`).
- [`app/services/`](app/services/): Business orchestration logic (`chat_service.py`).
- [`app/agents/`](app/agents/): Multi-agent research pipeline (`pipeline/` route table and orchestrator, `specialized/` agents, `shared/` code).
- [`app/schemas/`](app/schemas/): Pydantic validation schemas.
- [`app/models.py`](app/models.py): SQLAlchemy models (`User`, `Conversation`, `ChatMessage`).
- [`app/database.py`](app/database.py): Engine, session generator (`get_db`), table initialization & default user seeding (`init_db`).
- [`app/config.py`](app/config.py): Centralized environment settings.
- [`docker-compose.yml`](docker-compose.yml): Multi-container definition for `finance-agent` (FastAPI) and `postgres`.
- [`Dockerfile`](Dockerfile): Python 3.11 environment.
- [`requirements.txt`](requirements.txt): Dependencies.
- [`.env.example`](.env.example): Environment variable template.

---

## Quickstart

### 1. Configure Environment Variables
Ensure `.env` inside `finance_agent_backend` contains:
```env
VERCEL_AI_GATEWAY_API_KEY=...

POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=finance_agent_db
POSTGRES_PORT=5432
POSTGRES_HOST=postgres
DATABASE_URL=postgresql+psycopg2://postgres:postgres@postgres:5432/finance_agent_db

DEFAULT_USER_USERNAME=finance_user
DEFAULT_USER_EMAIL=user@financeagent.local
DEFAULT_USER_FULL_NAME=Finance User
```

### 2. Run with Docker Compose
From inside `finance_agent_backend/`:
```bash
docker compose up --build
```
This will:
1. Start the `finance_postgres` container and initialize the database.
2. Wait for the PostgreSQL healthcheck to report healthy.
3. Launch `finance_agent`, create its tables, and add the first user, who is the admin.

### 3. Set Up Logins
Every route except the health checks needs a login. Set the admin's email and password once (it asks for the password):
```bash
docker exec -it finance_agent python scripts/manage_users.py set-admin owner@example.com
```
Add and manage other people on the admin page (the people icon in the header); each sets their own password at their first
login, under "First time here?". The same script does it without the page (`add`, `list`, `reset`, `disable`, `enable`).

`FRONTEND_ORIGINS` in `.env` must name the address the frontend is served from, and `SESSION_COOKIE_SECURE` must be `true`
where the app is served over https.

**AI keys and credit.** The admin's chats run on `VERCEL_AI_GATEWAY_API_KEY` and are not limited. Everybody else needs credit
and a gateway key of their own before they can chat or upload. On the **Users** page, open **Manage** next to a person:
1. Add the dollars they paid. A mistake is corrected with a minus amount; every entry stays listed.
2. Create a key on the AI Gateway dashboard with the limit the page names ($0.50 above the credit, never resetting), and paste it.
3. After a later top-up, raise the key's limit by the same amount.

A person is warned when 80% of their credit is used, counted from the latest top-up, and can start nothing new at 100%. A
running report always finishes. Keys are stored encrypted with `GATEWAY_KEYS_SECRET` from `.env` (`.env.example` shows how to
create one).

**Usage.** The cost of every AI call is saved in the `ai_calls` table, as the gateway states it. The **Usage** tab next to
**Users** adds it up per day, person, report type and agent, and lists the latest chats and uploads with their cost. Chats from
before costs were saved do not appear.

### 4. Verify Endpoints

- **Swagger UI**: Open **[http://localhost:8000/docs](http://localhost:8000/docs)**
- **Overall Health Check**:
  ```bash
  curl http://localhost:8000/health
  ```
- **Database Status**:
  ```bash
  curl http://localhost:8000/db-status
  ```
- **Log in, then chat** (the login is kept in `cookies.txt`; delete it afterwards):
  ```bash
  curl -c cookies.txt -X POST http://localhost:8000/auth/login \
    -H "Content-Type: application/json" \
    -d '{"email": "owner@example.com", "password": "your password"}'
  curl -b cookies.txt http://localhost:8000/user/me
  curl -b cookies.txt -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "What can you do?"}'
  ```

---

## Hot-Reloading & Persistence
- Any edit to Python source code in `finance_agent_backend` automatically triggers hot-reload without rebuilding the container.
- PostgreSQL data is persisted across container restarts in the Docker named volume `postgres_data`.

---

## Release the Local App
Raise `version` in `pyproject.toml`, merge it, then push a tag with the same
number (`v0.1.0`). GitHub packs the app, tries it on fresh Mac, Linux and Windows computers, and publishes the release and
the [install page](../site/index.html). The release also holds `research-terminal.rb`; copy it to `Casks/` in the `homebrew-tap`
repository, so that Homebrew offers the new version. GitHub Pages must be set to deploy from GitHub Actions once, in the repository settings.
After the first release, remove "coming soon" from the main README.
