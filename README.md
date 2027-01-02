# Research Terminal

Ask about a US-listed company and get a research report from its 10-K filings: a financial audit, moat, risks, forecast and
DCF valuation. Every figure from a filing links to the place it comes from.

Reports are written by AI and can be wrong. They are not investment advice.

## Use it on your computer

For Mac and Linux. You need nothing else installed, only a [Vercel AI Gateway](https://vercel.com/ai-gateway) key, which pays for the AI.
Open the Terminal app, paste this line and press Enter:

```bash
curl -fsSL https://satyamtank07.github.io/Research-Terminal/install | sh
```

It asks for your key and opens the app in your browser. Choose an email and a password there, then ask about a company; its
latest three 10-Ks are downloaded the first time.

| To | Do this |
|---|---|
| open it again | `research-terminal` |
| stop it | press Ctrl+C in its terminal window |
| update it | stop it, then run the install line again |
| change the Vercel key | `research-terminal key` |
| set a new password | `research-terminal password` |
| remove the program, keep your data | `rm -rf ~/.research-terminal/program ~/.local/bin/research-terminal` |
| remove everything, **also your chats and filings** | `rm -rf ~/.research-terminal ~/.local/bin/research-terminal` |

**What leaves your computer.** Your account, chats, filings and key are kept in `~/.research-terminal`. Your questions and the
text of the filings go to AI models through Vercel. The SEC receives your email with each download, as it requires. Share
prices are looked up at Yahoo Finance by ticker, and the page loads its fonts from Google.

## Work on the code

- [`finance_agent_backend/`](finance_agent_backend/README.md): FastAPI, LangGraph agents and PostgreSQL with pgvector, run with
  Docker Compose. Its README also covers logins, AI credit and running it on a server.
- [`finance_agent_frontend/`](finance_agent_frontend/README.md): React and Vite, run with Bun.

**Release the local app.** Raise `version` in `finance_agent_backend/pyproject.toml`, merge it, then push a tag with the same
number (`v0.1.0`). GitHub packs the app, tries it on fresh Mac and Linux computers, and publishes the release and the
[install page](site/index.html). GitHub Pages must be set to deploy from GitHub Actions once, in the repository settings.
