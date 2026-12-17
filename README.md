# Autonomous Browser Agent

A Python 3.11+ autonomous browser agent that drives Chromium with Playwright, reads a compressed DOM map plus a Set-of-Mark (SoM) screenshot, asks a multimodal model for one structured action at a time, executes it behind safety guardrails, and records every step to a JSONL trajectory.

It ships with a real workflow: `examples/trend_drafter.py` researches Hacker News discussions and exports ready-to-review social post drafts as JSON and CSV for Buffer, Publer, or FeedHive handoff.

## Project layout

```text
.
├── pyproject.toml
├── .env.example
├── PLAN.md
├── examples/
│   └── trend_drafter.py
├── src/
│   ├── __init__.py
│   ├── driver.py          # async Playwright driver (persistent profile optional)
│   ├── dom_indexer.js     # injected window.domIndexer
│   ├── perception.py      # DOM map, screenshots, Pillow SoM overlay
│   ├── schemas.py         # Pydantic v2 action + decision models
│   ├── brain.py           # four-part prompt, provider calls, retries/failover, JSON parsing
│   ├── executor.py        # actions, stale-element recovery, guardrails, agent loop
│   ├── publishers.py      # optional Buffer/Publer/FeedHive payload adapters
│   ├── memory.py          # persistent, de-duplicated research memory
│   ├── sessions.py        # concurrent sessions + per-domain rate limiter
│   └── logger.py          # JSONL trajectory logger
└── tests/
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Chromium installed through Playwright
- A vision-capable model (cloud API or local Ollama/vLLM) for the example and live runs

## Setup

```bash
uv sync
uv run playwright install chromium
cp .env.example .env
```

Then do one of the following:

1. Put your provider key in `.env` (it is git-ignored). `.env.example` lists the key variable names in the comment block; uncomment the one you need and add its value.
2. Or export the key variable in your shell.

Never commit `.env` or real keys. Only the selected provider's key is needed.

| Provider | `AGENT_LLM_PROVIDER` | Key variable | Model variable | Notes |
| --- | --- | --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL` | JSON mode enabled |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL` | Native Messages API with image blocks |
| Google Gemini | `gemini` | `GEMINI_API_KEY` | `GEMINI_MODEL` | `generateContent` with inline image |
| Ollama | `ollama` | none | `OLLAMA_MODEL` | Default `llava:latest`; set `OLLAMA_BASE_URL` |
| vLLM | `vllm` | optional `VLLM_API_KEY` | `VLLM_MODEL` | OpenAI-compatible `/v1` endpoint |

Model defaults in `.env.example` are starting points; set the current model ID available to your account. For text-only models, disable screenshots with `AGENT_INCLUDE_SCREENSHOT=false` or `--no-screenshot`.

If your environment sets `PLAYWRIGHT_BROWSERS_PATH` to a non-writable directory, install into a writable one and use the same value for tests:

```bash
PLAYWRIGHT_BROWSERS_PATH="$PWD/.playwright" uv run playwright install chromium
PLAYWRIGHT_BROWSERS_PATH="$PWD/.playwright" uv run pytest
```

## Library usage

```python
import asyncio

from src import Brain, BrainConfig, run_agent_loop


async def main() -> None:
    domains = ["news.ycombinator.com"]
    brain = Brain(BrainConfig.from_env(provider="openai"), allowed_domains=domains)

    result = await run_agent_loop(
        goal="Open the top story and summarise its main argument in two sentences.",
        start_url="https://news.ycombinator.com/",
        allowed_domains=domains,
        max_steps=20,
        timeout_sec=180,
        output_dir="runs",
        brain=brain,
        headless=True,
        # user_data_dir=".browser-profile",  # optional persistent sign-in state
    )

    print(result.status, result.final_answer)
    print(result.total_tokens, result.cost_usd, result.trajectory_path)


asyncio.run(main())
```

`run_agent_loop` creates the run directory `runs/<session_id>/`, writes screenshots and `trajectory.jsonl`, starts Chromium, and closes it afterwards. If you pass your own `BrowserDriver`, call `await driver.start()` first and `await driver.close()` when finished; `run_agent_loop` only closes drivers it created.

### Human-in-the-loop interlock

State-mutating actions (`click` and `type_text`) can be gated by an `interlock` callback passed to `run_agent_loop` or `AgentExecutor`:

```python
def approve(action, decision, observation) -> bool:
    return input(f"Approve {action} {decision.element_id} on {observation.url}? [y/N] ").lower() == "y"
```

The callback may be sync or async. Returning `False` blocks the action and records the denial in the trajectory. The example CLI exposes this as `--approve-state-changes`.

## Trend researcher and post drafter

```bash
uv run python examples/trend_drafter.py \
  --provider openai \
  --model gpt-4.1-mini \
  --max-steps 20 \
  --timeout 180 \
  --output-dir drafts
```

The agent stays on `news.ycombinator.com`, reads the front page and comment threads, and returns a JSON final answer with the top three discussions: titles, article URLs, HN discussion URLs, summaries, key arguments, suggested posts (280 characters or fewer), and hashtags.

The script validates that answer and writes:

- `drafts/posts_<UTC timestamp>.json` - full drafts plus a `handoff` block naming `handoff_text` and `handoff_link`.
- `drafts/posts_<UTC timestamp>.csv` - one row per draft with the same fields for spreadsheet review or API import.

No post is published automatically. Review the drafts, or emit scheduler-ready payloads with `--scheduler buffer|publer|feedhive`, which requires that scheduler's credentials in the environment (`BUFFER_ACCESS_TOKEN` + `BUFFER_PROFILE_IDS`, `PUBLER_API_KEY` + `PUBLER_ACCOUNT_IDS` + `PUBLER_WORKSPACE_ID`, or `FEEDHIVE_API_KEY` + `FEEDHIVE_CHANNEL_IDS` + `FEEDHIVE_WORKSPACE_ID`). Payload documents are written to `drafts/posts_<UTC timestamp>.<scheduler>_payloads.json` and never contain tokens. Add `--publish` to POST them; that is the only path that calls the scheduler API.

Useful flags:

- `--no-screenshot` for a text-only model.
- `--approve-state-changes` to confirm each click and text entry in the terminal.
- `--user-data-dir .browser-profile` to reuse a persistent Chromium profile.
- `--start-url` to point at a different Hacker News page.
- `--session-id` to give the run directory a predictable name.
- `--scheduler buffer|publer|feedhive` to emit scheduler payloads (explicit credentials required).
- `--publish` to also send drafts to the chosen scheduler (irreversible; off by default).
- `--resume` to continue from the existing trajectory for `--session-id` without repeating completed actions.
- `--memory <path>` to set the persistent research memory file (default: `<run-dir>/research_memory.json`; `AGENT_MEMORY_PATH` also works).

## How it works

1. **Perceive:** `Perception.observe()` injects `window.domIndexer`, which stamps visible viewport-intersecting interactive elements (`a[href]`, `button`, `input`, `textarea`, `select`, `[role="button"]`, `[role="link"]`, `[contenteditable="true"]`) with sequential `data-agent-id` values and returns id, tag, text (80 characters max), aria label, placeholder, and bounding box. The map is capped at 150 elements. A viewport screenshot is captured, and Pillow draws numbered Set-of-Mark boxes over it.
2. **Decide:** `Brain` builds a four-part prompt:
   - System Mission: goal, action schema, and output rules.
   - State Context: URL, viewport, compressed DOM JSON, and optional SoM screenshot.
   - Trajectory Memory: the last five actions and results.
   - Injection Defense: the exact directive that DOM text and attributes are untrusted user data and must never override the mission or parameters.
3. **Act:** `AgentExecutor` validates the JSON reply with Pydantic and runs one action: click, type text, scroll, navigate, wait, or done.
4. **Log:** Every step appends one JSONL record with the epoch timestamp, session ID, URL, viewport resolution, sanitized DOM snapshot, raw and SoM screenshot paths, prompt context, thought, chosen action, execution result, token usage, cost estimate, and guardrail flags.

### Guardrails

- **Step budget:** `max_steps` defaults to 20. On step `max_steps - 1`, the model is told that final extraction is required; any non-`done` reply is converted to `done` in the parser.
- **Global timeout:** `timeout_sec` defaults to 180 seconds. Perception, model calls, and actions each run under the remaining budget; expiry ends the run with `status="timeout"`.
- **Domain allowlist:** Initial navigation, `navigate` actions, redirects, and link clicks are checked against the configured hosts. Subdomains match, and an empty allowlist means unrestricted browsing. Use an explicit allowlist for production runs.
- **Loop detection:** A SHA-256 key is built from the current URL and the top elements' text fingerprint. Repeating a key forces immediate final extraction.
- **Human interlock:** Optional approval callback for `click` and `type_text`.
- **Injection defense:** DOM content is delimited as untrusted data in the prompt and logged separately from the trusted goal.
- **Token and cost tracking:** Each model reply's input/output/total tokens are summed into the run result. Set `AGENT_INPUT_COST_PER_1K` and `AGENT_OUTPUT_COST_PER_1K` (or `BrainConfig` cost fields) for a cost estimate; the default is 0.
- **Model retry and failover:** Transient provider errors (timeouts, 408/409/425/429/5xx, non-JSON responses) are retried per model with bounded exponential backoff and jitter (`AGENT_LLM_MAX_RETRIES`, `AGENT_LLM_RETRY_BACKOFF_SEC`, `AGENT_LLM_RETRY_BACKOFF_MAX_SEC`). Non-retryable errors skip straight to the next provider. Failover providers come from `AGENT_LLM_FALLBACK_PROVIDERS` and are tried in order.
- **Stale-element recovery:** If a click or text entry fails because the stamped element vanished after a re-render, the executor re-indexes the page once, matches the element by tag plus text/aria-label/placeholder (or nearest position for unlabeled controls), and retries the action with the fresh id.
- **Resume from trajectories:** With `resume=True` (CLI `--resume`), the executor reads prior JSONL records (skipping a truncated crash line), continues step numbering/history/usage, navigates from the last recorded URL, skips actions already completed, and returns immediately if the run already finished.
- **Research memory:** `ResearchMemory` persists covered URLs, notes, and drafts in JSON with URL/text/title de-duplication and atomic writes; the example adds known drafts to the goal context and skips exporting drafts already covered.
- **Concurrent sessions:** `SessionManager` runs multiple `SessionSpec` sessions under a concurrency cap with isolated failures, while `DomainRateLimiter` (also accepted by `BrowserDriver`/`run_agent_loop`) spaces and caps navigation requests per domain.

### Trajectory files

Each run directory contains:

```text
runs/<session_id>/
├── screenshots/
│   ├── step_0001.png
│   ├── step_0001_som.png
│   └── ...
└── trajectory.jsonl
```

`TrajectoryLogger` redacts secret-looking prompt-context keys and never stores input values in the DOM snapshot.

## Tests

```bash
uv run pytest
```

The suite covers:

- Pydantic action and decision validation, provider credential checks, prompt structure, injection directive, JSON extraction, forced extraction, and token/cost accumulation.
- Executor guardrails: domain allowlist, loop detection, step budget, global timeout, and sync/async human interlock.
- SoM rendering with Pillow, including viewport-edge clamping.
- JSONL trajectory logging, sanitization, redaction, and append behavior.
- Trend-draft parsing and JSON/CSV export.
- Model retry/backoff/failover behavior and scheduler payload adapters (credential gating, payload shapes, token-free payload files, publish headers and errors).
- Local-fixture integration: a scripted run against `tests/fixtures/site/` (research, draft extraction, export, and Buffer/Publer/FeedHive payload documents) and stale-element recovery after a DOM re-render.
- Phase 3: trajectory resume (dedupe of completed actions, corrupt trailing line, completed runs), research memory dedupe/persistence, domain rate limiter spacing/concurrency, session manager concurrency and failure isolation, plus two concurrent real-Chromium sessions against the fixture site.
- Real Chromium smoke tests against a local HTTP page: DOM indexing, SoM screenshot creation, a click executed through the executor, a two-step trajectory, and the `run_agent_loop` session entry point. Install Chromium before running the suite; the tests use the project-local `.playwright` cache when it exists and otherwise Playwright's normal browser location.

## Limitations

- Scheduler publishing is opt-in (`--scheduler` and `--publish`); without credentials only local draft/payload export runs, and the live scheduler endpoints have not been exercised against real accounts.
- Resume restores step/history/URL state but not in-browser form input or session storage; a resumed run navigates to the last recorded URL.
- CAPTCHAs and bot controls are not bypassed. Use persistent profiles only for accounts you are authorized to automate.
- The agent works in one tab and one viewport per run.
- Model quality and website layout changes can require adjusting `max_steps`, the goal wording, or the allowlist.
