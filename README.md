# Research Terminal

Ask about a US-listed company and get a research report from its 10-K filings: a financial audit, moat, risks, forecast and
DCF valuation. Every figure from a filing links to the place it comes from.

Seven AI agents write the report and an eighth answers follow-up questions, but code does the maths: the models make judgements
and write the text, while ordinary Python reads the statements, calculates the numbers and checks the quotes.

Reports are written by AI and can be wrong. They are not investment advice.

[What you can ask](#what-you-can-ask) · [How it works](#how-it-works) · [Why trust the numbers](#why-trust-the-numbers) ·
[Results](#results) · [Limits](#limits) · [Run it](#run-it) · [Licence](#licence)

## What you can ask

| Report | Example | What you get |
|---|---|---|
| Full report | "Full 10-K research report on Coca-Cola" | everything below in one report, with an investment thesis |
| DCF valuation | "DCF valuation of Apple with a 9% WACC" | fair value per share, bull / base / bear cases, sensitivity tables, and what the share price already assumes |
| Financial audit | "Financial statement audit of Nvidia" | margins, cash conversion, debt, one-off items and warning signs over several years |
| Business and moat | "Business model and moat analysis of Amazon" | revenue mix, competitors, and only the moats the filing supports |
| Risk factors | "Risk factor analysis of Tesla" | ranked risks, and what changed since last year's filing |

Then ask follow-up questions, such as "why did the margin fall?". They are answered from the saved report, without running the
agents again.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> S[Supervisor]
    S --> B[Business Strategist]
    S --> A[Financial Auditor]
    S --> R[Risk Analyst]
    B --> F[Forecasting Analyst]
    A --> F
    R --> F
    F --> V[Valuation Specialist]
    V --> L[Lead Synthesizer]
    L --> O([Report with citations])
    S -.->|follow-up question| P[Report Answerer]
    P -.-> C([Answer from the saved report])
```

This is the full report; the shorter reports run only the agents they need.

| Agent | Its job |
|---|---|
| Supervisor | finds the company, year and report type in the question, and any WACC or growth rate the user sets |
| Business Strategist | reads Item 1 for the revenue mix, competitors and moat |
| Financial Auditor | reads the three statements, calculates the ratios and takes out one-off items |
| Risk Analyst | ranks the risks in Item 1A and the legal matters, and compares them with the year before |
| Forecasting Analyst | builds a 5 to 10 year cash flow forecast from the audited numbers and management's guidance |
| Valuation Specialist | works out the discount rate, the DCF value and the growth the share price implies |
| Lead Synthesizer | puts the report together and adds the citations |
| Report Answerer | answers follow-up questions from a saved report |

If one agent fails, the others carry on and the report says what is missing.

## Why trust the numbers

- **Code does the maths.** Figures from the financial statements are read by code from the XBRL tags that companies file with
  the SEC, with the printed tables as a backup, and checked: for example, assets must equal liabilities plus equity. A model
  may pick between printed values or suggest a correction, but only a number that is printed in the filing is accepted.
- **A gap, not a guess.** A number that cannot be read or confirmed is shown as missing, by name. Without a debt figure, the
  report gives no fair value per share.
- **Quotes are checked.** Every quote is compared with the filing and dropped if it is not there. The report shows the
  filing's words, not the model's.
- **Models do not type figures.** They write a placeholder, and code fills in the number. A sentence with a made-up figure is
  removed.
- **Every source is one click away.** A citation opens the 10-K next to the report, at the quoted sentence or table.

## Results

How often the numbers read from a filing match a reviewed answer key:

| Tested on | Values | Correct | Wrong | Left blank |
|---|---|---|---|---|
| Companies used while building it (15 companies, 47 filings, 24 fields) | 1,112 | **98.3%** | 0% | 1.7% |
| Companies never seen before (11 companies, 1 filing each, 4 of the harder fields) | 41 | **82.9%** | 4.9% (2 values) | 12.2% |

The second row is the fairer test, and it missed the target set beforehand (at least 90% correct, at most 1 wrong). It is a
small sample, scored once in December 2026. Its answer key was made by two separate teams of AI readers.

The tests, answer keys and saved results are in [`finance_agent_backend/evals/`](finance_agent_backend/evals). They also cover
the routing of questions, moats, risks, one-off items and invented figures.

## Limits

- It is built for 10-Ks. It does not use earnings calls, news or analyst estimates, and does not compare a company with its peers.
- It is not built for banks, insurers or real estate companies, whose statements work differently.
- Debt is the figure most often left blank on new companies, and without it there is no fair value per share.
- Choosing which risks matter most, and which costs are one-offs, is still weaker than reading the numbers.
- Share prices come from Yahoo Finance and can be late or missing.

## Tech stack

| Part | Built with |
|---|---|
| [`finance_agent_backend/`](finance_agent_backend/README.md) | Python 3.11, FastAPI, LangGraph, PostgreSQL 16 with pgvector |
| [`finance_agent_frontend/`](finance_agent_frontend/README.md) | React 19, TypeScript, Vite, Tailwind CSS, Bun |
| AI models | through [Vercel AI Gateway](https://vercel.com/ai-gateway), with one key |

In the backend, `app/agents/specialized/` has one folder per agent, `app/agents/pipeline/` decides which agents run, and
`app/services/ingestion/` turns a filing into searchable text, tables and tagged numbers.

## Run it

You need Docker, [Bun](https://bun.sh) and a [Vercel AI Gateway](https://vercel.com/ai-gateway) key, which pays for the AI.

1. Start the backend. Put your key in `.env` as `VERCEL_AI_GATEWAY_API_KEY` before the last line:

   ```bash
   cd finance_agent_backend
   cp .env.example .env
   docker compose up --build
   ```

2. In a second terminal, set your login (it asks for a password):

   ```bash
   docker exec -it finance_agent python scripts/manage_users.py set-admin you@example.com
   ```

3. Start the frontend from the top folder, then open http://localhost:5173:

   ```bash
   cd finance_agent_frontend
   bun install
   bun run dev
   ```

4. Download a company's 10-K from [SEC EDGAR](https://www.sec.gov/edgar/search/) as an `.htm` file, upload it in the app, and
   ask about the company. Two or three years of filings give a better report.

The [backend README](finance_agent_backend/README.md) covers logins, AI credit and running it on a server.

### Without Docker (coming soon)

A one-line install for Mac, Linux and Windows is built but **not released yet, so the commands below do not work today**. It
will need only the Vercel key, and will download the 10-Ks by itself.

<details>
<summary>Install, update and remove</summary>

Mac and Linux, in the Terminal app ([what the script does](site/install)):

```bash
curl -fsSL https://satyamtank07.github.io/Research-Terminal/install | sh
```

Windows 10 and 11, in PowerShell ([what the script does](site/install.ps1)):

```powershell
irm https://satyamtank07.github.io/Research-Terminal/install.ps1 | iex
```

Mac with Homebrew; then type `research-terminal`:

```bash
brew install satyamtank07/tap/research-terminal
```

It asks for your key and opens the app in your browser. Choose an email and a password there, then ask about a company; its
latest three 10-Ks are downloaded the first time.

| To | Do this |
|---|---|
| open it again | `research-terminal` |
| stop it | press Ctrl+C in its terminal window |
| update it | stop it, then run the install line again (Homebrew: `brew upgrade research-terminal`) |
| change the Vercel key | `research-terminal key` |
| set a new password | `research-terminal password` |

| To remove | Mac and Linux | Windows | Homebrew |
|---|---|---|---|
| the program, and keep your data | `rm -rf ~/.research-terminal/program ~/.local/bin/research-terminal` | `Remove-Item -Recurse -Force ~\.research-terminal\program, ~\.local\bin\research-terminal.exe` | `brew uninstall research-terminal` |
| everything, **also your chats and filings** | `rm -rf ~/.research-terminal ~/.local/bin/research-terminal` | `Remove-Item -Recurse -Force ~\.research-terminal, ~\.local\bin\research-terminal.exe` | `brew uninstall --zap research-terminal` |

</details>

**What will leave your computer.** Your account, chats, filings and key are kept in `~/.research-terminal`. Your questions and the
text of the filings go to AI models through Vercel. The SEC receives your email with each download, as it requires. Share
prices are looked up at Yahoo Finance by ticker, and the page loads its fonts from Google.

## Licence

[MIT](LICENSE)
