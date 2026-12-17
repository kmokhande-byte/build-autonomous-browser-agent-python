# Autonomous Browser Agent — Build Plan

## Goal and users

Build a Python 3.11+ autonomous browser agent that drives Chromium with Playwright, perceives a page through a compressed DOM map and Set-of-Mark screenshots, asks a multimodal model for a structured next action, executes that action safely, and records an auditable JSONL trajectory.

Primary users are developers who want a local, inspectable research/browser automation agent, and the included `examples/trend_drafter.py` workflow that turns trending technical discussions into ready-to-review social posts.

Working definition: `uv run pytest` passes, and the example runs against a reachable site when the user supplies model credentials.

## Scope

In scope for Phase 1: package metadata and environment template; async Playwright driver with persistent-profile support; DOM indexer and Pillow SoM renderer; Pydantic v2 schemas; four-part multimodal prompt builder with Gemini/OpenAI/Anthropic/Ollama/vLLM HTTP providers; executor with all six actions and safety guardrails; JSONL trajectory logger; trend-research example exporting JSON and CSV drafts; unit tests and README.

Out of scope for now: direct Buffer/Publer/FeedHive publishing (drafts are exported for handoff), parallel tabs, a hosted UI, CAPTCHA bypass, and long-term memory.

## Architecture

- **Driver (`src/driver.py`):** owns one Playwright instance, browser/context, and active page. Uses a normal context or `launch_persistent_context(user_data_dir)`.
- **Perception (`src/dom_indexer.js`, `src/perception.py`):** stamps visible viewport elements with IDs, returns a compact map, captures screenshots, and overlays numbered boxes.
- **Decision (`src/brain.py`):** builds mission, state, trajectory memory, and injection-defense prompt sections; sends text plus optional SoM image; validates JSON with Pydantic.
- **Execution (`src/executor.py`):** maps actions to Playwright calls and enforces step budget, timeout, allowlist, loop detection, approval interlock, forced extraction, and usage tracking.
- **Audit (`src/logger.py`):** appends one sanitized JSON object per step.
- **Example (`examples/trend_drafter.py`):** researches Hacker News and writes JSON/CSV drafts to `drafts/`.

Secrets come from environment variables only. No server, database, or auth boundary is needed because this is a local Python library and CLI example.

## Risks and assumptions

- Model replies can be malformed; parsing is defensive and bad replies become recoverable step errors.
- Site layouts vary; only visible viewport-interactive elements are indexed.
- Browser tests require Playwright Chromium; unit tests remain independent of network and browser.
- The example needs reachable sites plus provider credentials and is not published anywhere.

## Phase 1: Complete local browser-agent slice

Goal: ship the full requested architecture with offline-verifiable guardrails and audit output.

- [x] Initialize the `uv` package, dependencies, environment template, and package metadata.
- [x] Implement the async driver, DOM indexer, perception, and SoM renderer.
- [x] Implement schemas, multimodal brain, providers, and forced final extraction.
- [x] Implement executor actions, guardrails, usage tracking, and `run_agent_loop`.
- [x] Implement the JSONL logger and trend-drafting example.
- [x] Add unit tests and README, then run the test suite and a browser smoke check.

Acceptance: `uv run pytest` passes and the example plus credential setup are documented.

## Phase 2: Reliability and publishing handoff

Goal: make repeated runs sturdier and scheduler-ready.

- [x] Add model-call retry/backoff and failover.
- [x] Add stale-element selector recovery.
- [x] Add optional Buffer/Publer/FeedHive payload adapters behind explicit credentials.
- [x] Add local-fixture integration tests.

Acceptance: a scripted local-site run completes without manual selector changes and emits scheduler-ready payloads.

## Phase 3: Multi-session operations

Goal: support longer unattended workflows.

- [x] Resume runs from JSONL trajectories.
- [x] Add persistent, de-duplicated research memory.
- [x] Add concurrent sessions with per-domain rate limits.

Acceptance: a stopped run resumes without repeating completed actions.
