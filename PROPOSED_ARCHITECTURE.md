# Proposed Architecture

Maps the SRS v1.0 / TDD v1.0 design onto this repository's real paths and constraints, per SRS §21 / TDD §16 step 3. Every deviation from the TDD's suggested shape is named and justified below (TDD Precedence rule: SRS > repository reality > TDD).

**Status: all nine phases complete** (Tool Framework → Reminders → Calendar → Email → Documents/Files → Ambient Events → Visual Memory → Automation → Cross-Domain Workflows; see IMPLEMENTATION_PLAN.md for the full per-phase record). This document and IMPLEMENTATION_PLAN.md together are the durable reference for every decision made across the effort, including for a future session without access to the original SRS/TDD PDFs (they left this session's context partway through Phase 8 — see that phase's "note on source material").

## Constraints this plan works within

- **No asyncio anywhere today** (`CURRENT_ARCHITECTURE.md` §7) — the whole app is `threading`-based. The TDD's Lane B (agent runtime) is asyncio-native. Rather than convert the vision/voice code to asyncio (a rewrite the SRS explicitly forbids — CA-002), a **new, small asyncio event loop runs on its own dedicated background thread**, exactly mirroring the TDD's own Figure 1 pattern (Lane A talks to Lane B only via a thread-safe bridge). `RealtimeVoiceAgent._execute_tool`, which is itself called synchronously from a threaded event-reading loop, bridges into this loop via `asyncio.run_coroutine_threadsafe(...).result()` — the same bridging idiom the TDD prescribes for the vision→app boundary, applied here to the voice→tool boundary.
- **`openai.OpenAI` is a synchronous client** — no `AsyncOpenAI` in use. Tools that call it run the blocking call via `asyncio.to_thread`, using a bounded default executor (`ThreadPoolExecutor(max_workers=2)`, per TDD Table 1) set on the agent runtime's event loop, so a slow network call never starves the loop or oversubscribes the Pi.
- **Pydantic is already an installed dependency** (transitive, via `openai`, v2.13.4) — promoting it to a direct dependency for `ToolMetadata`/`ToolResult`/args models (TOOL-002) adds no new footprint (CA-005).
- **No test framework exists yet.** Phase 1 adds `pytest` + `pytest-asyncio` as dev dependencies — required by TEST-001/TEST-002 and unavoidable for testing the executor's `async def invoke`.
- **No migrations framework, no ORM.** The existing `event_store.py` already establishes the repo's persistence idiom: stdlib `sqlite3`, one file per concern, per-thread connections via `threading.local()`, WAL mode, idempotent `CREATE TABLE IF NOT EXISTS` schema (no version table, no forward-only migration files). New tables (`tool_audit` now; `pending_action`, `reminder`, etc. in later phases) **follow this existing idiom** rather than introducing TDD §11's forward-only-SQL-file migration runner. This is a deliberate deviation: DATA-004 ("repeatable migration mechanism") is `[SHOULD]`, and CA-005 prefers the repository's existing approach over new infrastructure. If schema evolution outgrows `CREATE TABLE IF NOT EXISTS` (a genuine `ALTER TABLE`/backfill need), a migration runner gets added at that point, not preemptively.
- **One flat package (`src/vision_ai/`) today.** The TDD's package boundaries (§4) are added as subpackages under it — `tools/`, `agent/`, `security/`, `reminders/`, `integrations/` — rather than a new top-level `assistant/` package (SRS §3.1 explicitly permits adapting paths as long as the responsibility split is preserved).
- **`httpx` was already installed transitively** (via `openai`) — promoted to a direct dependency in Phase 3 for provider HTTP (TDD Table 1). **`cryptography`** is new (Phase 3), specifically for `Fernet` encryption of OAuth tokens at rest (SEC-002) — stdlib has no authenticated-encryption primitive to build this on without rolling one, which CA-005's "prefer lightweight deps" doesn't ask for over a well-audited standard library.

## Package layout (Phase 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 additions)

```
src/vision_ai/
├── tools/
│   ├── __init__.py
│   ├── base.py          # AssistantTool, ToolMetadata, ToolResult, RiskLevel, ErrorCode; + confirmation_summary() (Phase 3)
│   ├── registry.py       # ToolRegistry: register/get/schemas_for
│   ├── web.py            # WebSearchTool — migrated from realtime_agent._web_search
│   ├── example_time.py   # CurrentTimeTool — worked example (docs/ADDING_A_TOOL.md)
│   ├── reminders.py      # Phase 2: Create/List/Update/CancelReminderTool (REM-001..004)
│   ├── timeutil.py       # Phase 3: validate_absolute_datetime, shared by reminders.py + calendar.py
│   ├── calendar.py       # Phase 3: List/Find/CheckAvailability/Create/Update/CancelEventTool (CAL-001..007)
│   ├── email.py          # Phase 4: Search/Read/Draft/SendEmailTool (MAIL-001/002/004/005)
│   ├── files.py          # Phase 5: List/ReadFileTool (FILE-001/002, DOC-001)
│   └── documents.py      # Phase 5: CreateWord/PowerPoint/PdfTool (DOC-004/005/006)
├── agent/
│   ├── __init__.py
│   ├── executor.py       # ToolExecutor — the 9-stage call path (TDD §3); only caller of .execute(); + redeem()/decline() (Phase 3); + max_result_chars cap (Phase 5)
│   ├── runtime.py        # AgentRuntime — dedicated asyncio loop + thread; invoke_sync()/redeem_sync()/decline_sync() bridges; exposes .registry/.loop
│   └── composition.py    # build_agent_runtime(settings, client) -> AgentComponents — the composition root
├── security/
│   ├── __init__.py
│   ├── authorization.py  # Principal, Origin, PolicyDecision, check() — based on TDD Listing 2, with corrections (see IMPLEMENTATION_PLAN.md Phase 1/2)
│   ├── audit.py           # AuditWriter — tool_audit table, redaction (SEC-008)
│   └── confirmation.py    # Phase 3: real PendingActionStore (rewritten from the Phase 1 stub — see IMPLEMENTATION_PLAN.md Phase 3)
├── reminders/              # Phase 2 — persistence + scheduling infra (not "tools" themselves)
│   ├── __init__.py
│   ├── store.py           # ReminderStore — SQLite CRUD, mirrors event_store.py's idiom
│   └── scheduler.py       # ReminderScheduler — AsyncIOScheduler bound to AgentRuntime's loop
├── integrations/           # Phase 3+4 — external service providers, behind protocols (ARCH-005, INT-001/002)
│   ├── __init__.py
│   ├── calendar_provider.py  # CalendarProvider Protocol + domain models (no Google-specific fields)
│   ├── oauth.py               # TokenStore — encrypted-at-rest, refresh-behind-lock, device-code flow (provider-agnostic, shared by Calendar + Gmail)
│   ├── google_calendar.py     # GoogleCalendarProvider — plain httpx REST calls, not google-api-python-client
│   ├── email_provider.py      # Phase 4: EmailProvider Protocol + domain models (no Gmail-specific fields)
│   └── gmail.py                # Phase 4: GmailProvider — plain httpx REST + stdlib email.message for MIME
├── files/                   # Phase 5 — scoped filesystem access (SEC-007, FILE-001/002)
│   ├── __init__.py
│   ├── scoped_fs.py         # ScopedFileSystem — the one chokepoint for every file path a tool touches
│   └── extract.py            # extract_text() — format dispatch (txt/md/pdf/docx/pptx/csv/xlsx)
├── documents/                # Phase 5 — the two-stage document-creation model (DOC-004..006)
│   ├── __init__.py
│   ├── specs.py               # DocumentSpec/PresentationSpec/PdfSpec — the model's only interface to creation
│   └── render.py               # render_docx/render_pptx/render_pdf — the deterministic half
├── ambient/                  # Phase 6 — the ambient event layer (SRS §7)
│   ├── __init__.py
│   ├── models.py               # AmbientEvent (matches SRS Appendix A), PerceptionObservation
│   ├── event_bus.py             # EventBus — bounded per-subscriber asyncio.Queue, drop-oldest, topic-isolated
│   ├── store.py                  # AmbientEventStore — ambient_event table (TDD Listing 5) + the 120s coalescing rule
│   ├── event_processor.py        # EventProcessor — per-track UNSEEN/PRESENT/GONE state machine (AMB-004/005)
│   ├── proactive.py               # score() (pure) + ProactivePolicy (AMB-006: quiet hours + rate floor)
│   └── composition.py             # build_ambient_layer() — wires it all onto AgentRuntime's existing loop
├── perception/                # Phase 6 — the vision -> ambient-event-layer boundary (TDD Table 1)
│   ├── __init__.py
│   └── adapter.py               # PerceptionAdapter — the ONLY new file that imports existing vision code
├── memory/                    # Phase 7 — visual memory (MEM-004..007)
│   ├── __init__.py
│   ├── models.py                # VisualObservation — matches TDD Listing 5's visual_observation schema
│   ├── visual_store.py           # VisualObservationStore — own SQLite file (see below for why not ambient_event.db)
│   ├── retrieval.py               # VisualMemoryQuery + search_visual_memory() — the TDD §10 retrieval-router seam
│   └── composition.py             # build_memory_layer() — a second, independent subscriber to the ambient event bus
├── automation/                # Phase 8 — the automation engine (AUTO-007)
│   ├── __init__.py
│   ├── models.py                # TriggerType/Trigger/Condition/Action/AutomationRule
│   ├── store.py                   # AutomationRuleStore — own SQLite file, Trigger/Condition/Action as JSON columns
│   ├── engine.py                   # AutomationEngine — ambient-bus subscriber (4th) + APScheduler cron jobs; AUTOMATION_PRINCIPAL_SCOPES
│   └── composition.py               # build_automation_layer()
├── realtime_agent.py      # MODIFIED (Phase 1-5, 7-8): generic registry-driven tool dispatch; confirm_action/cancel_action; VOICE_PRINCIPAL_SCOPES; describe_camera migrated out in Phase 7
├── guardian.py            # MODIFIED (Phase 1+2+6+7+8): builds AgentComponents + ambient + memory + automation layers, wires reminder/ambient speech + vision_context/automation_context; shared _speak_with_listener_paused (Rule of Three, Phase 6)
├── config.py               # MODIFIED (Phase 2+3+5+6+7): local_timezone, google_client_id/secret, token_encryption_key, allowed_file_roots, AmbientSettings, ProactiveSettings, MemorySettings
├── cli.py                  # MODIFIED (Phase 3+4): calendar-auth + email-auth commands (shared device-flow helper)
├── reminders/scheduler.py  # MODIFIED (Phase 8): on-loop-safe aschedule()/aunschedule() -- fixes a real Phase 2 deadlock, see IMPLEMENTATION_PLAN.md Phase 8
├── security/authorization.py # MODIFIED (Phase 8): unattended-origin check also catches risk-implied confirmation, not just the explicit flag -- closes an AUTO-007 gap, see IMPLEMENTATION_PLAN.md Phase 8
└── ... (all other existing modules unchanged)
```

Also added in `tools/`: `vision.py` (Phase 7) — `VisionMemoryContext` + the five `vision.*` tools (VIS-001..005); `automation.py` (Phase 8) — `AutomationContext` + `automation.create_rule`/`list_rules`/`delete_rule`; `timeutil.py` gained `validate_hhmm()` (Phase 8).

**Why `visual_observation` lives in its own SQLite file, not `ambient_event.db`.** TDD Listing 5 declares `visual_observation.event_id` as a real SQL foreign key into `ambient_event`, which SQLite only enforces within one database file. Every other domain in this codebase already gets its own file (`ambient_events.db`, `reminders.db`, `confirmations.db`, `oauth_tokens.db`, ...) rather than a shared one — merging visual memory into `ambient_event.db` just to get a real, cascading FK would break that established one-file-per-domain convention for a single table. `event_id` is instead a plain, non-enforced logical reference — the same pattern `tool_audit.correlation_id` already uses against `pending_action.id`. A visual observation slightly outliving its source ambient event (if the latter were pruned first) is harmless; in practice it doesn't happen with default retention settings (ambient events: 90 days, visual memory: 30).

## Why the ambient layer runs a second tracking pass instead of reusing ChildSafetyMonitor's

TDD §8's per-track dedup state machine (AMB-004) assumes track continuity across frames. `CURRENT_ARCHITECTURE.md` §4 documents that the production monitoring loop (`ChildSafetyMonitor.run()`) doesn't have that: it calls `detector.detect()` (no tracking) through one `YoloDetector` instance shared sequentially across every camera, specifically because a single model instance isn't safe to call concurrently. `YoloDetector.track()` (ByteTrack) already existed in this codebase, but only in the separate `multi-track` CLI command's per-camera-instance pattern — never in the path this ambient layer needs to attach to.

Changing `ChildSafetyMonitor`'s own loop to track was rejected: ByteTrack's tracker state is inherently per-stream, so the existing shared-instance design would corrupt tracking identity the moment it started tracking instead of just detecting — fixing that would mean giving `ChildSafetyMonitor` per-camera detector instances, a real behavior change to code CA-002 says not to rewrite without a documented reason (and this repo already works correctly today without needing one). Instead, `perception/adapter.py` runs a **second, independent** per-camera tracking pass, reusing the *exact* pattern already proven in `cli.run_multi_camera_tracking` — existing, working vision logic reused in a new orchestration context (ARCH-003), not new vision logic. It reads frames via `CameraWorker.peek_latest()` (non-consuming, the same method `RealtimeVoiceAgent.describe_camera` already uses), so it runs alongside `ChildSafetyMonitor`'s own `get_latest()`-based consumption without interference. The tradeoff is real and worth naming: this means YOLO inference runs twice per frame on cameras where both the ambient layer and the safety monitor are active (once via `.detect()` for risk assessment, once via `.track()` for ambient events) — accepted because unifying them would require rearchitecting the safety-monitoring loop's threading model, which is explicitly out of scope (CA-002) for a phase whose job is adding ambient events, not refactoring child-safety monitoring.

## A cross-thread-bridge deadlock pattern to watch for in future phases

Phase 8 found and fixed a real, confirmed production deadlock in Phase 2's `ReminderScheduler` (full account in IMPLEMENTATION_PLAN.md's Phase 8 section) with a shape worth naming generally, since it's exactly the kind of bug that passes every existing test and only bites in production: a component bound to `agent_runtime.loop` that exposes a *cross-thread bridge* method (`run_coroutine_threadsafe(coro, self._loop).result()`, used so callers on some *other* thread can safely schedule work onto that loop) is safe when called from a genuinely different thread, but deadlocks if called from code that is *already running on that same loop* — such as a tool's own `execute()`, since `ToolExecutor` runs every tool on `agent_runtime.loop`. The bridge blocks the calling thread waiting for a callback that can only run once that thread returns control to the loop, which it never does while blocked.

The fix pattern, now established by `reminders/scheduler.py`'s `aschedule()`/`aunschedule()` and followed from the start by `automation/engine.py`'s `arm_schedule()`/`disarm_schedule()`: any component bound to `agent_runtime.loop` that a *tool* might call directly needs **two** entry points for the same operation — a synchronous, cross-thread-safe one (for callers on a different thread, e.g. `guardian.py`'s constructor) and a plain `async def` one that calls the underlying operation directly with no marshaling (for callers already on the loop, i.e. tool `execute()` methods). Any future phase adding a new scheduler-like component bound to `agent_runtime.loop` should check which category its callers fall into before reaching for the cross-thread bridge by default.

## How the SRS's canonical call path maps onto this codebase today

SRS Appendix B / TDD §3: `Observe → Convert to Events → Store/Retrieve Context → Reason → Select Tools → Authorize → Execute → Audit → Respond`.

Today there is exactly **one** caller of tool logic: `RealtimeVoiceAgent._drive_conversation()`, reacting to OpenAI Realtime API server events. That loop's "reason / select tools" step is delegated to OpenAI's Realtime session itself, which decides when to call a function — unchanged, and out of scope for the tool framework. Concretely, for any registry tool (`web.search`, `reminder.create`, ...):

```
Realtime session decides to call e.g. "reminder_create" (mangled; see below)
  → RealtimeVoiceAgent._execute_tool("reminder_create", {"title": ..., "due_ts": ...})
      → name-map lookup: "reminder_create" -> "reminder.create"
      → _invoke_registered_tool("reminder.create", args)
          → AgentRuntime.invoke_sync("reminder.create", args, principal)   # bridge
              → asyncio.run_coroutine_threadsafe(executor.invoke(request), loop).result()
                  → ToolExecutor.invoke()  # resolve → validate → authorize → classify →
                                            #   confirm (if applicable) → execute → audit
                      → CreateReminderTool.execute(...)
      ← ToolResult(success, message, error_code, ...)
  ← plain string returned to the Realtime session (unchanged output contract)
```

As of Phase 2, `_tool_definitions()`/`_execute_tool()` source this generically from `registry.schemas_for(principal)` (TOOL-008) — Phase 1 only had `web.search` and kept a hardcoded dict entry for it; adding reminders forced generalizing this (see IMPLEMENTATION_PLAN.md Phase 2, correction #1, for why: dots aren't legal in Realtime function names, which Phase 1 never actually exercised). `describe_camera` stayed on the old if/elif path through Phase 6; Phase 7 migrated it into the registry as `vision.describe_scene`, so it now reaches the model through the same generic path as everything else. `get_daily_summary` still **stays on the old if/elif path** — on reaching Phase 7 it turned out not to map to any VIS-*/MEM-* requirement (it summarizes the child-safety `EventStore`, a different domain from ambient/visual memory), so migrating it was deliberately skipped rather than done speculatively.

## Principal and scopes

There's no multi-user concept yet. `RealtimeVoiceAgent` constructs a single `Principal(user_id="local_user", scopes=VOICE_PRINCIPAL_SCOPES, origin=Origin.USER_INTERACTIVE)` for every tool call it makes, where `VOICE_PRINCIPAL_SCOPES` (a module-level constant as of Phase 4, specifically so it's testable without constructing a full agent) currently covers `web.read`, `reminder.read`/`write`, `calendar.read`/`write`, `email.read`/`write`/`send`, (Phase 5) `files.read`/`documents.write`, (Phase 7) `vision.read`, and (Phase 8) `automation.read`/`write` — good enough until a real multi-user setup needs per-user scope negotiation. `origin` now does actually vary as of Phase 8: `AutomationEngine` (`automation/engine.py`) constructs its own `Principal` with `AUTOMATION_PRINCIPAL_SCOPES` (same value as `VOICE_PRINCIPAL_SCOPES` today, kept as a separate constant so the two can diverge) and `origin=Origin.AMBIENT_RULE` or `Origin.SCHEDULED` depending on which kind of rule fired — the first real use of either value since Phase 1 defined them. Reminder *firing* itself still deliberately does **not** go through `ToolExecutor` with `Origin.SCHEDULED`, since firing isn't "invoking a tool with a risk decision to make" — it's the scheduler directly speaking a fixed, already-approved string, unlike an automation rule invoking an *arbitrary* registered tool.

`confirm_action`/`cancel_action` (Phase 3) are deliberately **not** scope-gated the way registry tools are — they always appear in `_tool_definitions()` regardless of the principal's scopes, because they only ever act on a pending action the *same* principal already passed authorization/classification for when it was created (`ToolExecutor.redeem`/`decline` check `pending.user_id == principal.user_id`). Gating them on a scope would be either meaningless (a scope broad enough to cover "confirm anything" defeats the point) or wrong (a scope narrow enough to matter would need to vary per pending action's own tool, which the model can't know in advance).

## Audit storage location

`AuditWriter` writes to `<parent of monitoring.event_log_directory>/assistant/assistant.db` (i.e. `artifacts/assistant/assistant.db` under current defaults) — a sibling of `artifacts/events/events.db`, not the same file. Rationale: `events.db` is explicitly the *child-safety monitoring* domain's log (its own docstring says so); the tool-audit trail is a different, general-assistant-runtime concern. Keeping them separate preserves `event_store.py`'s existing responsibility boundary (ARCH-003) rather than retrofitting an unrelated table into it. No new `Settings` field is introduced for this in Phase 1 — the path is derived from the existing `event_log_directory` setting to avoid growing the config surface for a single new table; a dedicated setting can be added if/when Phase 2's `reminder` table and later tables warrant a real `assistant_db_directory` config key.

## What Phase 1 deliberately does NOT touch

- Camera/vision pipeline (`camera.py`, `multi_camera.py`, `detector.py`, `vision_providers.py`) — untouched, per TEST-002/CA-002.
- `voice.py`, `wake_word.py`, `audio_providers.py` — untouched.
- `event_store.py` and its schema — untouched (audit gets its own file/table, see above).
- `describe_camera` / `get_daily_summary` tool paths — stay as-is (see above).
- `config/cameras.yaml` plaintext-credential history — addressed separately, outside this refactor (user directed: leave git history as-is; camera password rotation is a manual follow-up outside this codebase).

## Forward look (unchanged from the SRS, restated for continuity)

Phases 2–9 slot into the `tools/`, `security/`, `agent/` seams built in Phase 1 without further orchestrator changes, per SRS §17 and TDD §18. The one open design question flagged there that matters early: whether `ChildSafetyMonitor`'s existing per-cycle analysis loop should itself start emitting `AmbientEvent`s (Phase 6) by wrapping `_inspect_and_handle`, or whether a new parallel `perception/adapter.py` subscribes to camera frames independently. That decision is deferred to Phase 6 planning — Phase 1 does not need it.
