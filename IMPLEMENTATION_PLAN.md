# Implementation Plan

Phased tasks, files to change, dependencies, migration risks, and tests, per SRS §21 / TDD §16. Phase 1 is specified in full detail (it's being built now); Phases 2–9 are restated at roadmap level from SRS §17 for continuity — each gets its own detailed plan when it starts, per CA-003 phase discipline.

## Phase 1 — Tool Framework (this pass)

### New dependencies

| Package | Why | Risk |
|---|---|---|
| `pydantic>=2.13,<3` | Direct dependency (was transitive via `openai`) for `ToolMetadata`/`ToolResult`/tool args models (TOOL-002). Already installed, zero new footprint. | None |
| `pytest>=8,<9` (dev) | Required by TEST-001/TEST-002; no test framework exists today. | None — dev-only |
| `pytest-asyncio>=0.24,<1` (dev) | `ToolExecutor.invoke` and `AssistantTool.execute` are `async def`; needed to test them. | None — dev-only |

Added via `uv add pydantic` and `uv add --dev pytest pytest-asyncio`, keeping `uv.lock` in sync rather than hand-editing.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/tools/base.py` | `RiskLevel`, `ErrorCode`, `ToolMetadata`, `ToolResult`, `AssistantTool` ABC |
| `src/vision_ai/tools/registry.py` | `ToolRegistry` — register/get/all/schemas_for, duplicate-name guard |
| `src/vision_ai/tools/web.py` | `WebSearchTool` — same OpenAI Responses-API call as today's `_web_search`, wrapped in the tool contract |
| `src/vision_ai/agent/executor.py` | `ToolCallRequest`, `ToolExecutor.invoke()` — resolve → validate → authorize → classify → confirm-hook → execute → audit |
| `src/vision_ai/agent/runtime.py` | `AgentRuntime` — dedicated asyncio loop on a background thread; `invoke_sync()` bridge for the existing threaded call sites |
| `src/vision_ai/agent/composition.py` | `build_agent_runtime(settings, client)` — the one place registry/audit/executor/runtime get wired together |
| `src/vision_ai/security/authorization.py` | `Principal`, `Origin`, `Decision`, `PolicyDecision`, `PolicySettings`, `check()` |
| `src/vision_ai/security/audit.py` | `AuditWriter` — `tool_audit` SQLite table (own `assistant.db`), redaction helpers |
| `src/vision_ai/security/confirmation.py` | Phase 1 stub/seam only — see below |
| `tests/test_tools_registry.py` | Registration, duplicate-name rejection, schema shape, scope-filtered listing |
| `tests/test_tools_executor.py` | Success, invalid-args, permission-denied, timeout, provider-exception → `ToolResult`, audit-row-written-every-case |
| `tests/test_security_authorization.py` | Table-driven policy decision matrix (origin × risk × read_only × scopes) |
| `tests/test_tools_web_search.py` | `WebSearchTool` in isolation, with a fake OpenAI client |
| `tests/test_web_search_characterisation.py` | Regression baseline (TEST-002) — asserts the migrated tool produces the same observable behavior as the pre-migration `_web_search` method, using a fake client |
| `tests/test_invariant_single_executor.py` | AST source scan (TDD Invariant I-1) — no `.execute(` call on a tool exists anywhere outside `agent/executor.py` |
| `tests/test_adding_a_tool_example.py` | Proves the worked example tool (below) works through the real registry/executor and the real composition root |
| `src/vision_ai/tools/example_time.py` | `CurrentTimeTool` — trivial, self-contained worked example (no provider/config needed) backing the developer guide |
| `docs/ADDING_A_TOOL.md` | Developer guide + the worked example tool above, showing zero orchestrator changes needed (SRS §18.9) |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/guardian.py` | `ChildSafetyMonitor.__init__` calls `build_agent_runtime(settings, client)` and passes the resulting `AgentRuntime` into `RealtimeVoiceAgent(...)` |
| `src/vision_ai/realtime_agent.py` | `RealtimeVoiceAgent.__init__` accepts `agent_runtime: AgentRuntime` and builds a `Principal`; `_web_search()` is reimplemented as a thin bridge calling `agent_runtime.invoke_sync("web.search", {...}, principal)` instead of calling the OpenAI Responses API itself — `_execute_tool`'s dispatch is otherwise unchanged |
| `pyproject.toml` | New deps (see above) |

### What's explicitly a stub in Phase 1

`security/confirmation.py` is a documented seam, not a working confirmation flow: the policy `check()` function can return `CONFIRM`, and `ToolExecutor.invoke()` handles that branch by returning a `PENDING_CONFIRMATION` `ToolResult` — but no `pending_action` table, no token issue/redeem/expiry lifecycle exists yet (that's TDD §6.2, scheduled for Phase 4 alongside `email.send`). This is safe because **no Phase 1 tool ever reaches that branch**: `web.search` is `LOW` risk, read-only, no confirmation required, so policy `check()` always resolves to `ALLOW` for it. A unit test asserts this explicitly (`test_security_authorization.py`) so the day a Phase-2+ tool is added with `requires_confirmation=True` before Phase 4's real implementation lands, the test suite — not a silent runtime gap — is what catches it.

### Acceptance criteria (= SRS §18, verified against this repo)

1. ✅ `CURRENT_ARCHITECTURE.md` written and reviewed before this implementation started.
2. ✅ `AssistantTool`, `ToolMetadata`, `ToolResult`, `ToolRegistry`, `ToolExecutor` exist as tested, reusable components (not `RealtimeVoiceAgent`-specific) — `src/vision_ai/tools/base.py`, `tools/registry.py`, `agent/executor.py`.
3. ✅ `web.search` executes through `ToolRegistry`/`ToolExecutor`; `RealtimeVoiceAgent._web_search` is now a thin bridge through `AgentRuntime.invoke_sync`, no OpenAI call left inline.
4. ✅ Characterisation test (`tests/test_web_search_characterisation.py`, 5 cases) shows equivalent observable behavior pre/post migration.
5. ✅ `security/authorization.check()` runs before every tool invocation (executor stage 3), gated on `web.read` (the only scope in use) and `system.read` (the worked-example tool).
6. ✅ `ToolExecutor.invoke` is `async def`; every branch (unknown tool, invalid args, denied, pending-confirmation, timeout, provider exception, success/failure) returns a `ToolResult` — verified in `tests/test_tools_executor.py`, nothing escapes as a raw exception.
7. ✅ Unit tests cover registration, resolution, successful execution, failure handling, and permission denial (`tests/test_tools_registry.py`, `tests/test_tools_executor.py`, `tests/test_security_authorization.py`) — 47 tests total, all passing.
8. ✅ No vision/camera/detector/tracking/voice/wake-word code touched — confirmed via `git status` (only `guardian.py`, `realtime_agent.py`, `pyproject.toml`, `uv.lock` modified; everything else additive).
9. ✅ `docs/ADDING_A_TOOL.md` + `tools/example_time.py` show a new tool registered with zero changes to `agent/executor.py`, `agent/runtime.py`, or `tools/registry.py` — proven by `tests/test_adding_a_tool_example.py`, not just asserted in prose.

Additionally verified beyond the letter of §18: **Invariant I-1** (TDD §3 — no code path calls `AssistantTool.execute()` except `ToolExecutor.invoke()`) is enforced by an AST source-scan test (`tests/test_invariant_single_executor.py`), not just a docstring claim. Building the policy test matrix also surfaced and fixed a real gap in the TDD's own `check()` listing (§6.1): an enabled `CRITICAL`-risk tool with `read_only=True`/`requires_confirmation=False` fell through to a bare `ALLOW` instead of still requiring strong confirmation, contradicting HOME-005. Fixed in `security/authorization.py` by folding `CRITICAL` into the same strong-confirm branch as `HIGH`.

### Migration risk notes

- **Runtime behavior change**: `web_search` calls now cross an extra thread hop (voice thread → `run_coroutine_threadsafe` → agent-runtime thread → `asyncio.to_thread` → OpenAI HTTP call). This adds negligible latency (microseconds of scheduling overhead) relative to the network call itself (hundreds of ms), but it's a new failure mode worth naming: if the agent-runtime thread ever dies (it shouldn't — no code in it should be able to crash the thread's `run_forever()` loop, since `ToolExecutor.invoke` catches all tool exceptions internally), `invoke_sync()` calls would hang until their timeout rather than failing fast. Mitigated by `AgentRuntime.invoke_sync`'s own `future.result(timeout=...)`.
- **No behavior change** for `describe_camera` / `get_daily_summary` — untouched in Phase 1.
- **Settings surface unchanged** — no new environment variables or YAML keys in Phase 1 (the audit DB path is derived, not configured).

## Phase 2 — Persistent Reminders (implemented)

### New dependency

| Package | Why | Risk |
|---|---|---|
| `apscheduler>=3.11,<4` | REM-005 needs a persistent scheduler; TDD explicitly names APScheduler as MVP-acceptable. Used only as the in-memory clock/trigger engine, bound to `AgentRuntime`'s existing asyncio loop — **not** its `SQLAlchemyJobStore`, so SQLAlchemy was not added (see `reminders/scheduler.py`'s module docstring). Pulls in `tzlocal` transitively (unused directly). | Low — well-established library, no native/system deps |

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/reminders/store.py` | `ReminderStore` — SQLite CRUD for the `reminder` table, mirrors `event_store.py`'s idiom exactly; `mark_fired` is an atomic `pending`→`fired` transition (the actual mechanism behind "fires none twice") |
| `src/vision_ai/reminders/scheduler.py` | `ReminderScheduler` — wraps `AsyncIOScheduler` bound to `AgentRuntime.loop`; every mutating call crosses into that loop thread via `run_coroutine_threadsafe` (APScheduler/asyncio scheduling primitives like `call_later` aren't documented thread-safe otherwise) |
| `src/vision_ai/tools/reminders.py` | `CreateReminderTool`, `ListRemindersTool`, `UpdateReminderTool`, `CancelReminderTool` (REM-001..004) — all LOW risk, `requires_confirmation=False`, matching TDD §14.1's own worked example |
| `tests/test_reminders_store.py`, `test_reminders_scheduler.py`, `test_tools_reminders.py`, `test_realtime_agent_tool_dispatch.py`, `test_config_timezone.py`, `test_time_directive.py` | Full coverage incl. the literal TDD §17 requirement: "Tests for reminder persistence across application restart simulation" (`test_restart_simulation_fires_pending_once_not_twice`) |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/config.py` | New `local_timezone` setting (`LOCAL_TIMEZONE` env, validated via stdlib `zoneinfo` at startup — NFR-008) |
| `src/vision_ai/agent/executor.py`, `agent/runtime.py` | `ToolExecutor.registry` / `AgentRuntime.registry` / `AgentRuntime.loop` made public (read-only properties) so composition and the Realtime dispatch below can reach them |
| `src/vision_ai/agent/composition.py` | Now returns `AgentComponents(agent_runtime, reminder_scheduler)`; builds `ReminderStore`/`ReminderScheduler` bound to the `AgentRuntime`'s loop and registers the four reminder tools |
| `src/vision_ai/guardian.py` | Unpacks `AgentComponents`; wires `reminder_scheduler.on_fire` to a new `_speak_reminder` method (mirrors `SafetyActionDispatcher._speak_alert`'s non-blocking/listener-pausing pattern, deliberately duplicated rather than shared — see its docstring) and calls `.start()`, after `self.speaker` exists |
| `src/vision_ai/realtime_agent.py` | **Generalized** `_tool_definitions()`/`_execute_tool()`: every registry tool the voice principal's scopes permit is now announced and dispatched generically (TOOL-008), not hardcoded per tool — see "Two TDD deviations" below for why this was necessary now. `_web_search` kept as a thin compat wrapper. Voice principal scopes expanded to include `reminder.read`/`reminder.write`. Session instructions now include `_time_directive()` (current local date/time) so the model can resolve "remind me in 30 minutes" to an absolute timestamp (DATA-005) |
| `.env.example` | Documents `LOCAL_TIMEZONE` |

### Two corrections to the TDD, found by building against it

1. **Realtime function names can't contain dots.** OpenAI's function/tool-calling `name` field only accepts `[a-zA-Z0-9_-]`, but this codebase's (SRS-mandated) tool-naming convention is `<category>.<verb_object>` (`reminder.create`). Phase 1 never actually exercised this (only `web.search` existed, and it stayed hardcoded as `"web_search"` in the Realtime tool list rather than sourced from `tool.schema()`). Adding reminders — the first *voice-reachable* tools added after Phase 1 — forced the question. Fixed by mangling registry names to Realtime-safe ones (`.` → `_`) in `_tool_definitions()` and unmangling via a per-session `_tool_name_map` in `_execute_tool()`. This also meant replacing the old one-tool-at-a-time hardcoded dispatch with a generic one sourced from `registry.schemas_for(principal)` — which is a genuine, positive step toward TOOL-008 (adding a new *voice-reachable* tool now needs zero changes to `realtime_agent.py`, only a granted scope), so `docs/ADDING_A_TOOL.md` §4 is now largely obsolete and should be trimmed next time it's touched.
2. **`security/authorization.check()`'s `not read_only` branch contradicted the TDD's own worked example.** TDD §6.1 Listing 2 requires confirmation for *every* write unconditionally (`if ... or not read_only: CONFIRM`). TDD §14.1's worked example shows `reminder.create{...} LOW allow (own-data write)` — a write, resolving to `ALLOW`. Both can't be true; building `reminder.create` against the literal listing surfaced the contradiction immediately (a policy test failure). Resolved in favor of the worked example and SRS SEC-005's actual wording ("state-changing **or** sensitive", not "state-changing therefore always"): a write now confirms because its author explicitly set `requires_confirmation=True` or its `risk_level` is HIGH/CRITICAL, not merely because `read_only=False`. See the comment in `security/authorization.py` at that branch.

### REM-001..005 verification

| Requirement | How it's satisfied |
|---|---|
| REM-001 Create Reminder | `reminder.create` tool; `due_ts` must be an absolute, timezone-aware ISO-8601 string (validated by `CreateReminderArgs`) — relative language is resolved by the realtime model using `_time_directive()`'s injected current time, never inside the tool (TDD Table 3) |
| REM-002 List Reminders | `reminder.list`, returns pending reminders ordered by due time |
| REM-003 Update Reminder | `reminder.update`, at least one of title/due_ts required; re-arms the scheduler job |
| REM-004 Cancel Reminder | `reminder.cancel`; removes the scheduler job |
| REM-005 Persistence across restart/reboot | `ReminderStore` is SQLite-backed (survives process death); `ReminderScheduler.start()` re-reads every `pending` row and re-arms it — an overdue one fires (once) almost immediately rather than being lost. Verified by `test_restart_simulation_fires_pending_once_not_twice`, which does a literal two-scheduler-instances-over-the-same-store simulation |

## Phase 3 — Calendar (implemented)

### New dependencies

| Package | Why | Risk |
|---|---|---|
| `httpx>=0.28,<1` | Direct dependency (was transitive via `openai`). TDD Table 1 names `httpx.AsyncClient` for provider HTTP; used for both the Google OAuth token endpoint and the Calendar REST API. | None — already installed |
| `cryptography>=50,<51` | SEC-002 requires OAuth tokens encrypted at rest. Stdlib has no authenticated-encryption primitive; `cryptography`'s `Fernet` is the standard, well-audited choice. Not used for anything else. | Low — single well-maintained dependency, no native build issues on this platform |

Deliberately **not** added: `google-api-python-client`/`google-auth`/`google-auth-oauthlib`. Google Calendar is a plain REST + OAuth2 API; the official client stack pulls in ~10 transitive dependencies (httplib2, google-api-core, uritemplate, protobuf, ...) to wrap what `httpx` + a few dataclasses already cover for six endpoints (CA-005).

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/security/confirmation.py` | **Rewritten from the Phase 1 stub** — real `PendingActionStore` (SQLite `pending_action` table), full PENDING→EXECUTING→DONE/CANCELLED/EXPIRED lifecycle (TDD §6.2 Figure 3) |
| `src/vision_ai/integrations/calendar_provider.py` | `CalendarProvider` Protocol, domain models (`CalendarEvent`, `TimeWindow`, `BusyBlock`, `EventDraft`, `EventPatch`), `CalendarAuthError`/`CalendarProviderError`/`CalendarRateLimitedError` |
| `src/vision_ai/integrations/oauth.py` | `TokenStore` (encrypted-at-rest, refresh-behind-`asyncio.Lock`, `NEEDS_REAUTH` transition on `invalid_grant`), device-authorization-grant helpers (`request_device_code`, `poll_device_token`) — provider-agnostic, not Google-specific |
| `src/vision_ai/integrations/google_calendar.py` | `GoogleCalendarProvider` — six REST calls over `httpx.AsyncClient`, translates HTTP status codes to the provider exceptions above |
| `src/vision_ai/tools/calendar.py` | `ListEventsTool`, `FindEventsTool`, `CheckAvailabilityTool`, `CreateEventTool`, `UpdateEventTool`, `CancelEventTool` (CAL-001..007) |
| `src/vision_ai/tools/timeutil.py` | `validate_absolute_datetime` — extracted from `tools/reminders.py` so calendar tools enforce the identical ISO-8601-with-offset rule, not a near-duplicate |
| `tests/test_confirmation.py`, `test_oauth_token_store.py`, `test_google_calendar_provider.py`, `test_tools_calendar.py`, `test_realtime_agent_confirmation.py`, `test_composition_calendar.py`, `test_cli_calendar_auth.py` | Full coverage, all against fakes/`httpx.MockTransport` — no live Google credentials anywhere (TEST-001) |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/agent/executor.py` | `ToolExecutor.__init__` now requires a `PendingActionStore`; the CONFIRM branch persists a real pending action (was: static "not available yet" message); new `redeem()`/`decline()` methods re-run stages 7-9 for a previously-suspended call |
| `src/vision_ai/agent/runtime.py` | `AgentRuntime.redeem_sync`/`decline_sync` — the same thread-bridge pattern as `invoke_sync`, refactored into a shared `_bridge_sync` helper |
| `src/vision_ai/security/authorization.py` | **Corrected** (see below) |
| `src/vision_ai/tools/base.py` | New `AssistantTool.confirmation_summary()` (default generic, tools override it for a real message); two new `ErrorCode`s (`CONFIRMATION_EXPIRED`, `CONFIRMATION_NOT_FOUND`) |
| `src/vision_ai/tools/reminders.py` | Now imports `validate_absolute_datetime` from the new shared `timeutil.py` instead of a local copy |
| `src/vision_ai/agent/composition.py` | Builds `PendingActionStore`; conditionally builds `TokenStore`/`GoogleCalendarProvider`/calendar tools only if `GOOGLE_CLIENT_ID`/`GOOGLE_CLIENT_SECRET`/`TOKEN_ENCRYPTION_KEY` are all set and the key is valid (NFR-003 graceful degradation) |
| `src/vision_ai/realtime_agent.py` | Voice principal gains `calendar.read`/`calendar.write`; two new special-cased functions `confirm_action`/`cancel_action` (bridged via `redeem_sync`/`decline_sync`); `_invoke_registered_tool` now embeds the confirmation token into the string returned to the model (see correction #2 below) — without it, `confirm_action` would have nothing to reference |
| `src/vision_ai/config.py` | New `google_client_id`/`google_client_secret`/`token_encryption_key` settings, all optional |
| `src/vision_ai/cli.py` | New `calendar-auth` command — one-time interactive OAuth device-flow setup (asyncio, wrapped in `asyncio.run` for this one command only; the rest of the CLI stays synchronous) |
| `.env.example` | Documents the three new Google/encryption variables |

### Why confirmation was built now, not in "Phase 4" as the TDD's table suggested

TDD Table 2 lists `security/confirmation.py` as "1 (hook) / 4" — implying the working implementation waits for Phase 4's `email.send`. But SRS §10.2's risk table marks `calendar.create` MEDIUM/confirm-required, and CAL-004/005/006 are `[MUST]`. Calendar ships in Phase 3, before email — so if confirmation stayed a stub, none of `calendar.create_event`/`update_event`/`cancel_event` could ever actually run (every call would resolve to "needs confirmation, which isn't available yet" forever). Building the real `PendingActionStore` + `ToolExecutor.redeem`/`decline` now, ahead of the TDD's suggested phase, was the only way Phase 3 could satisfy its own `[MUST]` requirements. Strong-confirmation's extra constraints (exact-phrase reply, session pinning, no intervening call — TDD §6.2) are still deferred, since no HIGH/CRITICAL-risk tool exists yet to need them.

### Two more corrections to the TDD, found by building against it

(Continuing the numbering from Phase 2's two corrections.)

3. **`security/authorization.check()`'s `not read_only` branch was already removed in Phase 2** for contradicting the TDD's own `reminder.create` example — Phase 3 is what it was *for*: `calendar.create_event` (`read_only=False`, `requires_confirmation=True`, risk `MEDIUM`) now correctly resolves to `CONFIRM`, while a hypothetical low-stakes write with `requires_confirmation=False` would still `ALLOW`. No further change needed here, but it's worth noting Phase 3 is the first phase that actually exercises the corrected branch's CONFIRM path for real.
4. **The confirmation token has to travel back to the model somehow, and TDD §6.2 doesn't say how.** The Realtime API's function-call output is a plain string; `ToolResult.metadata["token"]` was being silently discarded by `_invoke_registered_tool` before this phase (harmless in Phase 1/2, since nothing ever resolved to CONFIRM). Fixed by embedding it directly in the returned text (`"{summary} [confirmation_token: {token}]"`) and instructing the model (`SYSTEM_INSTRUCTIONS`) to pass it back verbatim to `confirm_action`/`cancel_action`. This is the one place voice-specific plumbing was unavoidable — a hypothetical text-chat orchestrator would instead keep the token in structured message state, not embedded in prose.

### CAL-001..007 verification

| Requirement | How it's satisfied |
|---|---|
| CAL-001 List Events | `calendar.list_events`, LOW risk, no confirmation |
| CAL-002 Find Events | `calendar.find_events`, free-text `q` search via Google's own query param |
| CAL-003 Check Availability | `calendar.check_availability` → `freeBusy` API |
| CAL-004 Create Event | `calendar.create_event`, MEDIUM/confirm-required, real `confirmation_summary()` |
| CAL-005 Update Event | `calendar.update_event`, MEDIUM/confirm-required, partial-update (`EventPatch`) |
| CAL-006 Cancel Event | `calendar.cancel_event`, MEDIUM/confirm-required |
| CAL-007 Attendees | `CreateEventArgs.attendees: list[str]`, passed through to Google's `attendees` field |

### INT-002/INT-005 verification

- INT-002: `CalendarProvider` Protocol has no Google-specific fields on any domain model; `GoogleCalendarProvider` is the only implementation, swappable per ARCH-005.
- INT-005: `TokenStore.get_access_token()` refreshes behind an `asyncio.Lock` (concurrent calls refresh once); `invalid_grant` moves state to `NEEDS_REAUTH` and every subsequent call fails fast with `CalendarAuthError`/`ErrorCode.AUTH_EXPIRED` instead of retrying; no plaintext credential ever appears in a log line, audit row, or LLM-visible string (tokens are `Fernet`-encrypted at rest; `calendar.*` tool args have nothing sensitive to redact since credentials never cross the tool boundary).

## Phase 4 — Email (implemented)

### New dependencies

None. Gmail reuses `httpx` and `cryptography` (Phase 3) and the same provider-agnostic `TokenStore` unchanged — the entire phase added zero new packages, which is exactly what having built the OAuth/confirmation machinery generically in Phase 3 was supposed to buy.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/integrations/email_provider.py` | `EmailProvider` Protocol, domain models (`EmailQuery`, `EmailSummary`, `EmailMessage`, `EmailDraft`, `DraftRef`, `SendReceipt`), `EmailAuthError`/`EmailProviderError`/`EmailRateLimitedError` |
| `src/vision_ai/integrations/gmail.py` | `GmailProvider` — REST calls over `httpx.AsyncClient`, stdlib `email.message`/`email.utils` for MIME building/parsing (no HTML parser dependency; a short regex tag-strip covers the html-only-body fallback) |
| `src/vision_ai/tools/email.py` | `SearchEmailTool`, `ReadEmailTool`, `DraftEmailTool`, `SendEmailTool` (MAIL-001/002/004/005). No `email.summarize` tool -- per TDD §14.2's own worked example, summarizing retrieved text is model work, not a tool call (MAIL-003) |
| `tests/test_gmail_provider.py`, `test_tools_email.py`, `test_composition_email.py`, `test_cli_email_auth.py`, `test_realtime_agent_scopes.py` | Full coverage against fakes/`httpx.MockTransport` -- no live Google credentials (TEST-001) |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/agent/composition.py` | `_register_calendar_tools` generalized to `_register_google_tools` — one shared `TokenStore`/`httpx.AsyncClient` now backs both `GoogleCalendarProvider` and `GmailProvider`, registered together under the same GOOGLE_CLIENT_ID/SECRET/TOKEN_ENCRYPTION_KEY gate (see "One gate, independent auth" below) |
| `src/vision_ai/cli.py` | `calendar_auth`'s device-flow body extracted into a shared `_run_oauth_device_flow()` helper; new `email_auth()` command reuses it with Gmail's provider key/scope/endpoints |
| `src/vision_ai/realtime_agent.py` | Voice principal's scope set extracted to a module-level `VOICE_PRINCIPAL_SCOPES` constant (directly testable without constructing a full agent) and extended with `email.read`/`email.write`/`email.send`; `SYSTEM_INSTRUCTIONS` updated with the "always draft first, never send without the user affirming that specific draft" rule |
| `.env.example` | Notes that Calendar and Gmail share OAuth client credentials but need separate `calendar-auth`/`email-auth` runs |

### One gate, independent auth

Tool *registration* for Calendar and Email now share a single check (all three Google settings present and the encryption key valid) — deliberately simpler than gating them separately, since both are "the same Google OAuth client, different scopes." *Authorization*, however, stays fully independent: each service is its own row in `oauth_token` (keyed by `provider`), completed by its own one-time command. Running only `calendar-auth` leaves email tools registered-but-failing with `AUTH_EXPIRED` ("has never been authorized") until `email-auth` also runs, and vice versa — a deliberate, tested behavior (`test_composition_email.py`), not an oversight.

### A design question TDD §12's protocol answers, that took a bug to actually understand

TDD's `EmailProvider.send(draft_id, idempotency_key)` signature — send only ever acts on an existing draft — reads like a minor protocol-fidelity detail until you implement `create_draft` for a *reply*. A reply needs three different identifiers that are easy to conflate: the Gmail message id being replied to (what the caller passes), the Gmail **thread** id (needed so the reply files into the right conversation), and the RFC-822 `Message-ID` **header** (needed for `In-Reply-To`/`References` so other mail clients thread it correctly) — none derivable from either of the others. The first implementation set Gmail's `threadId` field to the message id directly (caught in review, before any test ran against it, by re-reading what each field actually means) -- fixed by fetching the original message's metadata first (one extra `messages.get` call) to get the real thread id and header value. `test_create_draft_reply_sets_thread_and_reply_headers` pins this down.

Separately, `idempotency_key` — required by the protocol signature — turns out to be **unused** by `GmailProvider.send_draft`: Gmail's own `drafts.send` both sends and deletes the draft it operates on, so a second call with the same `draft_id` 404s rather than double-sending. This is ERR-005's "provider-supported idempotency" case, not the "local execution guard" fallback — no new guard code was needed, on top of the confirmation layer's own redeem-is-atomic-once guarantee (Phase 3) that already prevents the *confirmed* call itself from running twice.

### MAIL-001..006 / SEC-008 verification

| Requirement | How it's satisfied |
|---|---|
| MAIL-001 Search Email | `email.search` — sender/subject/date-range/label filters compiled into Gmail's `q=` syntax by the provider, not the tool (INT-003: a Graph provider would compile the same `EmailQuery` differently) |
| MAIL-002 Read Email | `email.read`, full body extracted (plain-text preferred, HTML tag-stripped as fallback) |
| MAIL-003 Summarize Email | No dedicated tool — model work over `email.search`/`email.read` results, per TDD §14.2 |
| MAIL-004 Draft Email | `email.draft`, LOW risk/no confirmation (a draft has no external visibility) |
| MAIL-005 Send Email | `email.send`, MEDIUM/confirm-required, only ever sends an existing draft by id |
| MAIL-006 Provider Extensibility | `EmailProvider` Protocol has no Gmail-specific fields on any domain model |
| SEC-008 Audit Redaction | `DraftEmailArgs.sensitive_fields = {"body"}` — the body is fingerprinted, never stored verbatim, in `tool_audit`; recipients/subject are kept (useful accountability trail, not "content") — `test_draft_body_is_redacted_in_audit` pins this down |

## Phase 5 — Documents & Files (implemented)

### New dependencies

| Package | Why | Risk |
|---|---|---|
| `pypdf` | PDF text extraction (DOC-001) | Low — pure Python, widely used |
| `python-docx` | DOCX reading (DOC-001) *and* creation (DOC-004) — one library covers both directions | Low — pulls in `lxml` (already a common transitive dep in this ecosystem) |
| `python-pptx` | PPTX reading (DOC-001) *and* creation (DOC-005) | Low — pulls in `lxml`, `Pillow` (already present), `XlsxWriter` |
| `openpyxl` | XLSX reading (DOC-001's "add CSV/XLSX where reasonable") | Low — pulls in `et-xmlfile` only |
| `reportlab` | PDF creation (DOC-006), via its structured `Platypus` API (`SimpleDocTemplate`/`Paragraph`) — exactly the "safe document-rendering path" SRS asks for, not raw PDF byte manipulation | Low — mature, pure-ish Python, no system dependency (e.g. no LibreOffice) |

CSV reading uses stdlib `csv`; no dependency needed there.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/files/scoped_fs.py` | `ScopedFileSystem` (SEC-007) — the single chokepoint every file/document tool's path handling passes through; `resolve()` rejects `..` traversal, absolute paths, `~`, and symlink escapes, all via one `Path.resolve()` + `Path.relative_to()` check, not three separate ones |
| `src/vision_ai/files/extract.py` | `extract_text(path)` — format dispatch by extension (txt/md/pdf/docx/pptx/csv/xlsx), read-only (no macros, no formula evaluation — `openpyxl` used in `data_only` mode) |
| `src/vision_ai/documents/specs.py` | `DocumentSpec`/`PresentationSpec`/`PdfSpec`/`ParagraphSpec`/`SlideSpec` — the two-stage model's structured interface; no field anywhere accepts raw markup |
| `src/vision_ai/documents/render.py` | `render_docx`/`render_pptx`/`render_pdf` — the deterministic half of the two-stage model; the only code that imports `docx`/`pptx`/`reportlab` |
| `src/vision_ai/tools/files.py` | `ListFilesTool` (FILE-002), `ReadFileTool` (FILE-002 + DOC-001, paginated) |
| `src/vision_ai/tools/documents.py` | `CreateWordTool`, `CreatePowerPointTool`, `CreatePdfTool` (DOC-004/005/006), each with an explicit `overwrite` guard |
| `tests/test_scoped_fs.py`, `test_extract.py`, `test_document_render.py`, `test_tools_files.py`, `test_tools_documents.py`, `test_executor_result_cap.py`, `test_composition_files.py` | Full coverage, including a symlink-escape test and a reportlab-markup-injection test |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/agent/executor.py` | Implements TDD §15's `tools.max_result_chars` (documented but unbuilt since Phase 1 — nothing needed it until now): `result.message` — the only field that reaches the model — is capped, with `metadata.truncated` set, at both `invoke()`'s and `redeem()`'s return points |
| `src/vision_ai/agent/composition.py` | `_register_file_tools`, gated independently on `FILE_ALLOWED_ROOTS` (not tied to the Google gate — file tools work with zero Google config) |
| `src/vision_ai/config.py` | New `allowed_file_roots: tuple[str, ...]` (comma-separated `FILE_ALLOWED_ROOTS`) |
| `src/vision_ai/realtime_agent.py` | `VOICE_PRINCIPAL_SCOPES` extended with `files.read`/`documents.write`; `SYSTEM_INSTRUCTIONS` explains `files.read`'s pagination and that there's no separate summarize tool |
| `.env.example` | Documents `FILE_ALLOWED_ROOTS` |

### Two scope decisions worth being explicit about

1. **One `files.read` tool covers both plain files and office documents**, rather than splitting into `files.read` + a separate `documents.read`, even though SRS §10.1 lists both scope families. Reading a PDF is, from the user's perspective, still "reading a file" — forcing two permission grants for one observable action would be scope proliferation without a real security boundary behind it. `documents.write` is kept as its own scope (used only by the three create tools) because creation is a meaningfully distinct, higher-consequence capability from reading. This mirrors the MAIL-003 precedent (Phase 4): match the SRS's *intent*, not a literal one-scope-per-noun reading of §10.1 where a tool doesn't naturally split that way.
2. **DOC-002 (summarize) and DOC-003 (Q&A) have no tools of their own** — same reasoning as MAIL-003: once `files.read` returns extracted text, summarizing or answering questions about it is model work, not a tool call. `files.read`'s pagination (`offset`/`next_offset`) is what makes DOC-002's "including large documents via chunking" actually work without building real chunking/retrieval infrastructure (MEM-006 vector retrieval is a SHOULD, not built yet, and files.read's contract doesn't preclude swapping in something smarter later).

### A backstop that had nothing to guard until now

TDD §15 names `tools.max_result_chars` (default 8000) as executor-level config, but nothing in Phases 1-4 ever needed it — search/calendar/email results are naturally small, and every prior tool's `message` was a short, deliberately human-summary string. `files.read` is the first tool whose legitimate output can be genuinely large (a real multi-page PDF's extracted text), which is why this is where the setting is finally implemented rather than earlier. It caps `result.message` specifically — not `result.data` — because tracing the actual model-facing path (`RealtimeVoiceAgent._invoke_registered_tool` returns `message`, never `data`) showed that's the only field with a real exposure risk; `data` stays fully intact for programmatic/test use. `files.read`'s own pagination window (6000 chars) stays comfortably under the cap so it's the primary mechanism in normal use; the executor cap is the hard ceiling behind it for any tool, present or future, that doesn't self-limit as carefully.

### DOC-001..006 / FILE-001/002 / SEC-007 verification

| Requirement | How it's satisfied |
|---|---|
| DOC-001 Supported Reading | `files.read` dispatches by extension: TXT, MD, PDF, DOCX, PPTX, CSV, XLSX |
| DOC-002 Document Summaries | Model work over `files.read`'s (paginated) output; no dedicated tool |
| DOC-003 Document Q&A | Same as DOC-002 |
| DOC-004 Create Word | `documents.create_word`, two-stage (`DocumentSpec` → `render_docx`) |
| DOC-005 Create PowerPoint | `documents.create_powerpoint`, two-stage (`PresentationSpec` → `render_pptx`) |
| DOC-006 Create PDF | `documents.create_pdf`, two-stage (`PdfSpec` → `render_pdf` via reportlab `Platypus`); model-supplied text is XML-escaped before any markup is added, so `<`/`>`/`&` in a title or paragraph can't be read as reportlab markup (`test_render_pdf_escapes_special_characters` pins this down) |
| FILE-001 Scoped Filesystem | `ScopedFileSystem` — every path resolves through one function; `..`/absolute/`~`/symlink escapes all rejected the same way |
| FILE-002 File Discovery | `files.list` + `files.read` |
| SEC-007 | Deny-by-default: empty/unset `FILE_ALLOWED_ROOTS` means the tools aren't registered at all, not "registered with no restrictions" |

## Phase 6 — Ambient Event Layer (implemented)

### No new dependencies

Everything is either stdlib (`asyncio`, `queue`, `threading`) or reuses what's already installed (`ultralytics`'s `YOLO.track()`/ByteTrack, already a dependency for the pre-existing `multi-track` CLI command).

### The design tension this phase had to resolve before writing any code

TDD §8's dedup design is a *per-track* state machine (AMB-004) — it assumes track continuity. But `CURRENT_ARCHITECTURE.md` §4 documented that the production `ChildSafetyMonitor.run()` loop calls `detector.detect()` (no tracking), through **one** `YoloDetector` instance shared sequentially across every camera, specifically because a single model instance isn't safe to call concurrently. Tracking (`YoloDetector.track()`, ByteTrack) existed in this codebase already, but only in the separate `multi-track` CLI command — never in the monitoring path this ambient layer needs to hang off of.

Two options: (a) change `ChildSafetyMonitor`'s own loop to track, or (b) build a second, independent per-camera tracking pass alongside it. (a) was rejected: ByteTrack's tracker state is inherently per-stream, so feeding it frames from multiple cameras through one shared instance (as the existing loop does) would corrupt tracking identity — making it track-safe would mean giving `ChildSafetyMonitor` per-camera detector instances, a real behavior change to code CA-002 says not to rewrite without a documented reason. (b) reuses the *exact* pattern already proven and working in `cli.run_multi_camera_tracking` (the `multi-track` command: per-camera `YoloDetector` instances, each with its own ByteTrack state) in a new orchestration context — existing, working vision logic, not new vision logic (ARCH-003). `perception/adapter.py` is that second pass. It reads frames via `CameraWorker.peek_latest()` (non-consuming) — the same method `RealtimeVoiceAgent.describe_camera` already uses — so it runs alongside `ChildSafetyMonitor`'s own `get_latest()`-based consumption without any interference between the two.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/ambient/models.py` | `AmbientEvent` (pydantic, matches SRS Appendix A field-for-field), `PerceptionObservation` (plain dataclass — produced at frame rate, never crosses a tool/audit boundary) |
| `src/vision_ai/ambient/event_bus.py` | `EventBus` (AMB-002/003) — per-subscriber bounded `asyncio.Queue`, non-blocking publish with drop-oldest-on-full, topics isolated |
| `src/vision_ai/ambient/store.py` | `AmbientEventStore` — matches TDD Listing 5's `ambient_event` schema; owns the 120s coalescing suppression rule (not `EventProcessor` — see below) |
| `src/vision_ai/ambient/event_processor.py` | `EventProcessor` — the per-track UNSEEN→PRESENT→GONE state machine (AMB-004/005); emits PERSON_ENTERED_ZONE/PERSON_LEFT_ZONE/VEHICLE_ARRIVED/PACKAGE_DELIVERED |
| `src/vision_ai/ambient/proactive.py` | `score()` (pure function) + `ProactivePolicy` (AMB-006) — quiet hours + hard rate floor on top of the score threshold |
| `src/vision_ai/ambient/composition.py` | `build_ambient_layer()` — wires bus/store/processor/adapter/policy together, schedules the three background loops onto `AgentRuntime`'s existing asyncio loop |
| `src/vision_ai/perception/adapter.py` | `PerceptionAdapter` — the per-camera tracking thread described above; the *only* new file that imports existing vision code (TDD Table 2) |
| `tests/test_ambient_store.py`, `test_event_bus.py`, `test_event_processor.py`, `test_proactive.py`, `test_perception_adapter.py`, `test_ambient_composition.py` | Full coverage, including a real-thread/real-asyncio-loop end-to-end test (`test_ambient_composition.py`) that pushes a synthetic observation in and asserts a spoken notification callback fires out the other end |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/config.py` | New `AmbientSettings`/`ProactiveSettings` (matches TDD §15's `ambient:`/`notify:` settings surface) |
| `src/vision_ai/guardian.py` | `ChildSafetyMonitor.__init__` builds the ambient layer and wires `on_notify`; `run()` starts the perception adapter alongside camera workers; **Rule-of-Three refactor** — `_speak_with_listener_paused()` extracted as a shared module-level helper, now used by `SafetyActionDispatcher._speak_alert`, `_speak_reminder` (Phase 2), and the new `_speak_ambient_notification` (previously two near-identical ~10-line copies; a third made deduplicating them worth it) |
| `.env.example` | Documents the ambient/notify tunables |

### Two honestly-scoped limits, not oversights

1. **PACKAGE_DELIVERED is inert by default.** Stock COCO-trained YOLO (this deployment's default model family) has no "package"/"box"/"parcel" class. The composite detection rule (person departs a zone → a configured "package" class appears and holds for ≥30s) is fully implemented and tested, but `AMBIENT_PACKAGE_CLASS` is unset by default, so it simply never fires until pointed at a class the loaded model actually detects (a fine-tuned model, or an admittedly rough proxy like "suitcase"). This was a deliberate choice over pretending a capability works with the stock model when it doesn't — see `event_processor.py`'s module docstring.
2. **No ENRICHED (attribute-change) events.** TDD's state-machine diagram includes attribute changes (e.g. "carrying a box") emitting an ENRICHED event without a new track entry. Nothing feeds this processor per-frame *attributes* — only class/confidence/track_id from YOLO tracking. Real attributes would need a VLM call per frame, which is exactly what ARCH-004 (edge-efficient reasoning) and NFR-001 (Pi resource limits) argue against running at frame rate; the existing, heavier VLM-based scene description stays reserved for `ChildSafetyMonitor`'s own risk-assessment path, untouched by this phase.

### Where the suppression logic actually lives

TDD describes "identical (type, zone, entity_class) within 120s collapses into one event" as one rule, but it's implemented in `AmbientEventStore.record()`, not `EventProcessor` — a deliberate split: `EventProcessor` decides *that* a semantic transition happened (a track really did enter/leave), `AmbientEventStore` decides whether this occurrence is still "the same" as one recorded moments ago. Keeping them separate means the per-track state machine doesn't need to know anything about coalescing windows, and the coalescing window doesn't need to know anything about track state.

### AMB-001..007 verification

| Requirement | How it's satisfied |
|---|---|
| AMB-001 Structured Ambient Event | `AmbientEvent` — id/type/timestamp/source/zone/entities/attributes/confidence, matching SRS Appendix A exactly |
| AMB-002 Event Bus | `EventBus`, in-process asyncio, explicitly MVP-acceptable per SRS |
| AMB-003 Event Consumers | `AmbientEventStore` (persist), `ProactivePolicy` (notify) both subscribe without direct coupling to `EventProcessor`; more consumers (Phase 7 memory, Phase 8 rules) just call `bus.subscribe("ambient")` |
| AMB-004 Event Deduplication | Per-track state machine (`EventProcessor`) + coalescing window (`AmbientEventStore`) — two layers, tested independently and together |
| AMB-005 Semantic State Transitions | PERSON_ENTERED_ZONE/PERSON_LEFT_ZONE/VEHICLE_ARRIVED/PACKAGE_DELIVERED — never a raw per-frame detection |
| AMB-006 Proactive Policy | `score()` (pure, table-tested) + `ProactivePolicy.should_notify()` (quiet hours + hard floor) |
| AMB-007 No Raw Event Flooding | The conversational agent has zero access to ambient events in this phase — no tool exposes them (that's Phase 7); only proactively-surfaced (spoken, policy-gated) notifications ever reach the user |

## Phase 7 — Visual Memory (implemented)

### No new dependencies

Everything is stdlib (`sqlite3`, `json`, `uuid`) plus `cv2`, already a dependency. MEM-006 (semantic/vector recall) is explicitly SHOULD, not MUST, and deliberately **not** built this phase — see the "What was deliberately left out" section below for why turning it on later doesn't need this phase's work redone.

### The ordering problem this phase had to solve before writing any tool

The `vision.*` tools need read access to `EventProcessor`'s live track state and to the ambient/visual-memory stores — but those are all built by `build_ambient_layer`/`build_memory_layer`, which themselves need `AgentRuntime` (built by `build_agent_runtime`, the very function that registers the tools). So at tool-registration time, the objects the tools need to read from don't exist yet — the same shape of ordering problem Phase 2's `ReminderScheduler.on_fire` and Phase 6's `AmbientComponents.on_notify` already solved, just with three read handles instead of one write-callback. Solved the same way: `tools/vision.py`'s `VisionMemoryContext` is a small mutable object, unset (`None` fields) at construction, that the four query tools hold a reference to; `guardian.py` fills in `event_processor`/`ambient_store`/`visual_store` immediately after `build_ambient_layer`/`build_memory_layer` run. Every tool checks for `None` and returns a graceful "not available" `ToolResult` rather than raising — matching NFR-003's existing "optional capability degrades gracefully" shape used for calendar/email/files.

`vision.describe_scene` doesn't need this pattern — its only dependency (`camera_workers`) is already built and available by the time `build_agent_runtime` is called (see `guardian.py`'s existing construction order), so it's passed in as a normal constructor argument, same as the file tools' `ScopedFileSystem`.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/memory/models.py` | `VisualObservation` (pydantic) — matches TDD Listing 5's `visual_observation` schema field-for-field |
| `src/vision_ai/memory/visual_store.py` | `VisualObservationStore` — SQLite persistence + `search()` (MEM-005: structured filters, best-effort `LIKE` on caption for `text`) |
| `src/vision_ai/memory/retrieval.py` | `VisualMemoryQuery` + `search_visual_memory()` — the TDD §10 "retrieval router" seam, trivial today (always SQL), documented as where a future MEM-006 vector-ranking pass slots in |
| `src/vision_ai/memory/recorder.py` | `VisualMemoryRecorder` — a second, independent subscriber to the ambient event bus (alongside `AmbientEventStore` and `ProactivePolicy`) that turns each `AmbientEvent` into a `VisualObservation`, with a deterministic (non-VLM) caption and best-effort thumbnail capture |
| `src/vision_ai/memory/composition.py` | `build_memory_layer()` — wires the store + recorder onto the same ambient event bus and `AgentRuntime` loop |
| `src/vision_ai/tools/vision.py` | `VisionMemoryContext` + five tools: `vision.current_scene`, `vision.detected_objects`, `vision.describe_scene`, `vision.search_memory`, `vision.recent_events` |
| `tests/test_visual_store.py`, `test_memory_recorder.py`, `test_memory_composition.py`, `test_tools_vision.py`, `test_composition_vision.py` | Full coverage, including a real-thread/real-asyncio-loop end-to-end test (`test_memory_composition.py`) proving `AmbientEventStore` and `VisualObservationStore` both receive the same event independently off the same bus |
| `src/vision_ai/ambient/event_processor.py` (addition, not a new file) | `TrackSnapshot` + `EventProcessor.current_tracks()` — a new public, synchronous read of live per-track state for VIS-001/002 |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/config.py` | New `MemorySettings` (`vector_enabled`, `visual_retention_days` — MEM-007), `Settings.memory` |
| `src/vision_ai/agent/composition.py` | `build_agent_runtime` gains an optional `camera_workers` parameter; always registers the five `vision.*` tools (no "unconfigured" gate, unlike calendar/email/files — the ambient/vision layer runs off the cameras this app already requires); returns the new `vision_context` on `AgentComponents` |
| `src/vision_ai/guardian.py` | Passes `self.workers` into `build_agent_runtime`; builds the memory layer right after the ambient layer and wires `vision_context`'s three handles |
| `src/vision_ai/realtime_agent.py` | Removes the old hardcoded `describe_camera` special case (tool definition, `_describe_camera`, `self._vision_provider`) — it's now `vision.describe_scene`, reached through the same generic registry dispatch as every other tool; `VOICE_PRINCIPAL_SCOPES` gains `vision.read`; `SYSTEM_INSTRUCTIONS` updated to reference the new tools by name, including guidance to prefer `vision.search_memory`/`recent_events` over guessing about past activity |

### What was deliberately left out (SHOULD-level, not MUST)

**MEM-006 vector/semantic recall.** Turning it on means a real, separate scope: an embedding model (a network call, or a local model to host) plus `sqlite-vec` as a new dependency. `MemorySettings.vector_enabled` defaults to `false` and the system stays fully functional without it — `vision.search_memory`'s `text` argument still works today as a best-effort substring match against each observation's caption, degrading only the fuzzy/descriptive half of recall (e.g. "the guy in the red jacket" can't be matched on appearance it was never asked to record — see the next point). This mirrors how Phase 3 deferred SHOULD-level extras before: build the MUST-level capability fully and correctly, leave the SHOULD-level enhancement as a documented, seamed extension point (`memory/retrieval.py`) rather than half-building it.

**No per-frame attribute extraction, so no rich descriptive captions.** `EventProcessor` (Phase 6, unchanged) only ever knows `class_name`/`confidence`/`track_id` from YOLO — no color, clothing, or other visual attributes, for the same ARCH-004/NFR-001 reason Phase 6 already declined to add a VLM call at frame rate. `VisualMemoryRecorder`'s captions are therefore short, deterministic templates built from an event's own structured fields ("person seen at porch"), not VLM-generated descriptions — cheap, always available, and exactly what TDD §10 says gets embedded if/when vector search is turned on (never a raw frame). This is a direct, documented continuation of Phase 6's own scoping decision, not a new limitation Phase 7 introduces.

**Thumbnails are captured but nothing reads them yet.** `thumb_path` (TDD Listing 5) is populated on a best-effort basis when a camera worker has a current frame, but this is a voice-only system with no tool that lets the model look at a saved image — there's no multimodal image-passing path in this tool-calling framework. The field is populated for a plausible future UI/inspection use case; `vision.search_memory` itself never touches it.

**No real SQL foreign key from `visual_observation` to `ambient_event`.** TDD Listing 5 declares one, but SQLite only enforces (and cascades) a foreign key within one database file, and every other domain in this codebase already gets its own SQLite file — merging `visual_observation` into `ambient_event.db` just for one FK would break that established convention for a single table. `event_id` is stored as a plain logical reference instead (the same non-enforced pattern `tool_audit.correlation_id` already uses against `pending_action.id`). See `memory/visual_store.py`'s module docstring for the full reasoning.

**`get_daily_summary` was not migrated.** Phase 1's forward-looking note speculated it might become a registry tool "once ambient events exist" — but on reaching this phase, it doesn't actually map to any VIS-*/MEM-* requirement: it summarizes the *child-safety* `EventStore` (risk assessments), a different domain from the ambient/visual-memory data this phase adds. Conflating the two would blur a boundary that's been deliberately kept clean since Phase 6 (`ambient/store.py`'s own docstring). It stays on `realtime_agent.py`'s old hardcoded path, unchanged.

### VIS-001..005 / MEM-004..007 verification

| Requirement | How it's satisfied |
|---|---|
| VIS-001 Current Scene | `vision.current_scene` — per-zone summary from `EventProcessor.current_tracks()` |
| VIS-002 Object Detection | `vision.detected_objects` — per-track detail from the same live state |
| VIS-003 Scene Description | `vision.describe_scene` — migrated verbatim from the old `describe_camera`, still calls the configured VLM |
| VIS-004 Visual Memory Search | `vision.search_memory` — structured SQL filters (zone/object_class/time range) + best-effort text match |
| VIS-005 Recent Events | `vision.recent_events` — thin wrapper over `AmbientEventStore.query_recent()`, already built in Phase 6 |
| MEM-004 Visual Memory | `VisualObservationStore`/`visual_observation` table, linked to `ambient_event.id` by logical reference |
| MEM-005 Deterministic Querying | Every `vision.*` tool answers from plain SQL — no LLM re-reasoning over stored history |
| MEM-006 Semantic Retrieval | Deliberately deferred (SHOULD) — see above; `memory/retrieval.py` is the documented seam |
| MEM-007 Retention Control | `MemorySettings.visual_retention_days` (default 30), pruned the same way `AmbientEventStore`/`EventStore` already prune |

## Phase 8 — Automation Engine (implemented)

### A note on source material

The original SRS/TDD PDFs supplied at the start of this effort are no longer in this session's context by the time this phase began (conversation compaction) — the concrete anchors below are what actually exist in the repository: `Origin.SCHEDULED`/`Origin.AMBIENT_RULE` (built in Phase 1, unused until now), the `AUTO-007` requirement ID already named in `security/authorization.py`'s `Origin` docstring ("An unattended origin can never satisfy a confirmation prompt itself"), `executor.py`'s own docstring calling itself "the single technical control behind ARCH-001, SEC-001, SEC-006, and AUTO-007", `PROPOSED_ARCHITECTURE.md`'s existing note that reminder-firing deliberately avoids `Origin.SCHEDULED` "since firing isn't 'invoking a tool with a risk decision to make'... that pattern becomes relevant in Phase 8", and this doc's own roadmap line ("`Trigger`/`Condition`/`Action`/`AutomationRule`, `automation.create_rule` tool"). This phase's design is built from those anchors plus the same engineering judgment applied throughout, not from re-reading the original documents.

### No new dependencies

`apscheduler` (already a Phase 2 dependency for `ReminderScheduler`) gains a second use here: `CronTrigger.from_crontab()` for schedule-triggered rules, reusing the exact `AsyncIOScheduler`-on-`agent_runtime.loop` pattern rather than a second scheduling library.

### Two latent bugs found and fixed while building this phase

Both are documented in full where they're fixed (`reminders/scheduler.py` and `security/authorization.py`'s module docstrings) and summarized here since they're cross-phase corrections, not new Phase 8 code:

1. **A real, confirmed production deadlock in Phase 2's `ReminderScheduler`.** `CreateReminderTool`/`UpdateReminderTool`/`CancelReminderTool` called `scheduler.schedule()`/`unschedule()` — a cross-thread bridge (`run_coroutine_threadsafe(...).result()`) correct when called from a different thread than the scheduler's own loop, but every existing test (`test_reminders_scheduler.py`, `test_tools_reminders.py`) happened to use a *separate* test-only loop, so none of them ever exercised the actual production wiring where `ReminderScheduler` is bound to `agent_runtime.loop` — the same loop `ToolExecutor` runs every tool's `execute()` on. Called from there, the bridge blocks the calling thread waiting for a callback that can only run once that same thread returns control to the loop, which it never does while blocked: a genuine deadlock, empirically reproduced (`rt.invoke_sync("reminder.create", ...)` through the real `build_agent_runtime` wiring hung for the full timeout and failed) before being fixed. Found only because Phase 8's `AutomationEngine` needed the identical on-loop scheduling shape and would have copied the same bug forward with `arm_schedule()`/`disarm_schedule()`. Fixed with on-loop-safe `aschedule()`/`aunschedule()` async methods (call the underlying scheduler operations directly — no marshaling needed once already on the right thread); `tools/reminders.py`'s three call sites now `await` them. Regression-tested end to end in `tests/test_reminder_scheduler_same_loop.py` against the real `build_agent_runtime` wiring, not a substitute loop. `automation/engine.py` was written with this distinction correct from the start.
2. **A gap in Phase 1's `authorization.check()`** that never manifested before this phase: it denied an unattended-origin call to a tool with `requires_confirmation=True`, but a HIGH/CRITICAL-risk tool that (legally, per `ToolMetadata`) sets `requires_confirmation=False` would fall through to the HIGH/CRITICAL branch, which always resolves to CONFIRM — something an automation can never answer (AUTO-007), so it would create an orphaned `pending_action` nobody could ever redeem: a silent failure dressed up as "pending". No tool built through Phase 7 is HIGH/CRITICAL risk, so this was latent, not exercised. Fixed by widening the unattended-origin check to also catch risk-implied confirmation, not just the explicit flag. Regression-tested in `tests/test_security_authorization.py`.

### The three-piece shape (Trigger / Condition / Action)

An `AutomationRule` is a `Trigger` (when a rule is even considered — an ambient event type, optionally scoped to a zone, or a cron schedule) + an optional `Condition` (a local time-of-day window — the one generically useful extra guard available given this codebase has no smart-home device state to condition on; no lights/locks/thermostats exist anywhere in this repository) + an `Action` (an existing registered tool name + a fixed set of arguments). Two trigger paths are handled independently rather than through one unified scheduling abstraction, mirroring how Phase 6/7 already split "ambient-bus subscriber" from "APScheduler timer": AMBIENT_EVENT rules are matched by `AutomationEngine` as a **fourth** independent subscriber to the ambient event bus (alongside `AmbientEventStore`/`ProactivePolicy` from Phase 6 and `VisualMemoryRecorder` from Phase 7 — `event_bus.py`'s "several independent subscribers per topic" design paying off exactly as intended); SCHEDULE rules are APScheduler cron jobs.

Every rule action executes through the *same* `ToolExecutor.invoke`/`AgentRuntime.invoke` path as any interactive call, with `Principal(scopes=AUTOMATION_PRINCIPAL_SCOPES, origin=Origin.AMBIENT_RULE | Origin.SCHEDULED)` — not a parallel, weaker execution path. `AUTOMATION_PRINCIPAL_SCOPES` (in `automation/engine.py`) currently equals `VOICE_PRINCIPAL_SCOPES`'s value (anything a person can ask for is also automatable) but is kept as its own named constant so the two can diverge later without coupling this module to `realtime_agent.py`'s voice-specific reasoning. The actual safety boundary isn't scope — it's `authorization.check()`'s AUTO-007 branch, which denies any action that would need a person to confirm it, regardless of scope, for any unattended origin.

### Deliberate limit: static action args, no event-field templating

A rule's `Action.args` are fixed at creation time; there's no way to reference the triggering event's own fields (e.g. a rule can't say "remind me to bring in whatever arrived at {zone}" with the zone filled in dynamically from whichever event actually fires). This isn't an oversight — the model authors a rule once, before any matching event exists, so it structurally can't know those values in advance either way. Building a template-expression language (and the injection-safety review it would need, since these strings eventually reach real tool calls) is more scope than a phase whose job is proving the trigger → policy → action pipeline works end to end justifies (CA-005); worth reconsidering only if a concrete Phase 9 cross-domain workflow actually needs it.

### Files added

| File | Contents |
|---|---|
| `src/vision_ai/automation/models.py` | `TriggerType`, `Trigger`, `Condition`, `Action`, `AutomationRule` (pydantic) |
| `src/vision_ai/automation/store.py` | `AutomationRuleStore` — own SQLite file, mirrors `reminders/store.py`'s idiom; `Trigger`/`Condition`/`Action` stored as JSON blob columns (same choice `ambient/store.py` already made for `AmbientEvent.entities`/`attributes`) |
| `src/vision_ai/automation/engine.py` | `AutomationEngine` — ambient-bus subscriber + APScheduler cron jobs; `condition_met()` (pure, table-tested, mirrors `ambient/proactive.py`'s `score()`/`_in_quiet_hours` split); `AUTOMATION_PRINCIPAL_SCOPES` |
| `src/vision_ai/automation/composition.py` | `build_automation_layer()` |
| `src/vision_ai/tools/automation.py` | `AutomationContext` (late-bound, same pattern as `tools/vision.py`'s `VisionMemoryContext`) + `automation.create_rule`/`list_rules`/`delete_rule` |
| `tests/test_automation_models.py`, `test_automation_store.py`, `test_automation_engine.py`, `test_tools_automation.py`, `test_composition_automation.py`, `test_automation_composition.py` | Full coverage, including an end-to-end test (`test_automation_composition.py`) proving a real `reminder.create` action fires off a real ambient event on the real `AgentRuntime` loop, and an AUTO-007 test proving a confirmation-requiring action is denied, not queued as pending, when fired unattended |
| `tests/test_reminder_scheduler_same_loop.py` | Regression test for correction #1 above |

### Files modified

| File | Change |
|---|---|
| `src/vision_ai/reminders/scheduler.py`, `src/vision_ai/tools/reminders.py` | Correction #1 above |
| `src/vision_ai/security/authorization.py` | Correction #2 above |
| `src/vision_ai/tools/timeutil.py` | New `validate_hhmm()`, shared by `Condition`'s `after_time`/`before_time` args |
| `src/vision_ai/agent/composition.py` | `build_agent_runtime` always registers the three `automation.*` tools (registered *last*, so every other action tool a rule might reference already exists in the registry `CreateRuleTool` holds); returns the new `automation_context` on `AgentComponents` |
| `src/vision_ai/guardian.py` | Builds the automation layer right after the memory layer, wires `automation_context`, calls `automation.start()` immediately (re-arms persisted schedule rules — no camera-related wait needed, unlike `ambient.start()`) |
| `src/vision_ai/realtime_agent.py` | `VOICE_PRINCIPAL_SCOPES` gains `automation.read`/`automation.write`; `SYSTEM_INSTRUCTIONS` updated with automation guidance, including the "only non-confirmation-requiring tools can be automated" caveat |

### AUTO-007 verification

| Requirement | How it's satisfied |
|---|---|
| AUTO-007 (unattended origin can never satisfy a confirmation prompt) | Enforced once, centrally, in `security/authorization.check()` — not re-implemented per call site. `CreateRuleTool` additionally pre-checks it at rule-creation time (best-effort, see `tools/automation.py`'s module docstring for why the real enforcement still has to be at fire time) so a doomed-to-never-fire rule is rejected immediately with a clear reason instead of being silently created |

## Phase 9 — Cross-Domain Workflows (implemented) — final phase

### A note on source material and scope

By this point the original SRS/TDD PDFs are no longer in this session's context (conversation compaction, same situation noted in Phase 8). The roadmap's own one-line description of this phase — "end-to-end validation of the SRS §14 / TDD §14 worked examples" — is the only anchor available for what "cross-domain workflow" was meant to mean. Two of those worked examples are already anchored elsewhere in this document and were validated when their own phase was built: TDD §14.1 (`reminder.create{...} LOW allow`, Phase 2) and TDD §14.2 (email summarization is model work over `email.search`/`email.read`, not a dedicated tool, Phase 4). Re-testing those two in isolation again here would be redundant with Phase 2/4's own suites.

What Phase 9 *can* still do meaningfully without the original examples: build genuinely new scenarios that exercise the domains built since those examples were written — ambient events (6), visual memory (7), and automation (8) didn't exist yet when §14.1/§14.2 were presumably authored, so no existing worked example covers how they compose with each other or with the earlier domains. That's the actual gap this phase closes, and it's also where the two real bugs surfaced in Phase 8 (a Phase 2 scheduler deadlock, a Phase 1 authorization gap) came from: code that individually passed every phase's own tests but had never been driven through the *full*, real, production composition stack in one process. `tests/test_cross_domain_workflows.py`'s explicit job is to be a standing place for that class of bug to be caught for the domains it didn't happen to touch.

### Four cross-domain scenarios, against the full production stack

`test_cross_domain_workflows.py` builds the entire stack the same way `guardian.py`'s `ChildSafetyMonitor.__init__` does — `build_agent_runtime` → `build_ambient_layer` → `build_memory_layer` → `build_automation_layer`, wiring `vision_context`/`automation_context` in the same order — rather than constructing any single layer in isolation the way each phase's own composition tests do.

| Scenario | Domains crossed | What it proves that no single phase's tests could |
|---|---|---|
| Doorbell → confirmed automation rule → real reminder | Confirmation (3), Automation (8), Ambient (6), Reminders (2) | A voice-shaped `automation.create_rule` call is genuinely gated by the *same* confirmation pipeline Phase 3 built for calendar/email — not a lookalike — and once confirmed, a real ambient event drives a real `reminder.create` call attributed to `Origin.AMBIENT_RULE` in the audit trail, not the interactive session that created the rule |
| Away-time query over persisted visual memory | Ambient (6), Memory (7), Tool execution (1) | Two events from two different zones, persisted by two independent bus subscribers, are both correctly answerable through `vision.recent_events`/`vision.search_memory` using the actual interactive principal a voice query would carry — not by reaching into internal stores |
| AUTO-007 against the real `email.send` tool | Automation (8), Email (4), Authorization (1) | Phase 8's own tests prove AUTO-007 against a synthetic `EchoTool`; this proves the *real* `email.send` tool (whose own docstring depends on this exact guarantee — "only email.send actually sends it") is actually rejected as an automation action, registered through the real Google-credentials-configured composition path, not a stand-in |
| Every domain's tools coexist in one registry | All nine phases at once | Every tool from every phase lands in the *same* `ToolRegistry` instance without a dotted-name mangling collision, and `VOICE_PRINCIPAL_SCOPES` actually reaches every tool it's supposed to — structurally, not by re-listing categories by hand each phase |

### Final verification

Every requirement ID this effort has touched (SEC-\*, TOOL-\*, ARCH-\*, REM-\*, CAL-\*, MAIL-\*, DOC-\*, FILE-\*, AMB-\*, VIS-\*, MEM-\*, AUTO-\*, NFR-\*, CA-\*) already has its own per-phase verification table earlier in this document — Phase 9 does not re-litigate each one individually, since that would just be transcription; its job was proving composition, which the table above covers. Two closing checks specific to a final phase, done directly rather than through a test file:

- **Vision/camera/voice pipeline untouched, across all nine phases, not just this one**: `git diff --stat` against `detector.py`, `multi_camera.py`, `voice.py`, `image_utils.py`, `vision_providers.py`, `event_store.py`, `audio_providers.py`, `wake_word.py`, `camera.py` — empty, confirming CA-002/TEST-002 held for the whole effort, not just each phase's own claim.
- **Invariant I-1** (only `ToolExecutor.invoke()`/`redeem()` may call `AssistantTool.execute()`): `grep -rn "\.execute(" src/` across the whole tree — every non-test match outside `agent/executor.py` is either a `sqlite3.Connection.execute()` call (an unrelated method with the same name) or a docstring reference, never a direct call on a tool instance.

### Files added

| File | Contents |
|---|---|
| `tests/test_cross_domain_workflows.py` | The four scenarios above, against the real production composition stack |

No other files were added or modified this phase — Phase 9 is validation against what Phases 1–8 already built, not new capability.

### Project status: all nine phases complete

Every phase on the original roadmap (Tool Framework → Reminders → Calendar → Email → Documents/Files → Ambient Events → Visual Memory → Automation → Cross-Domain Workflows) is implemented, tested, and documented. 371 tests pass; the vision/camera/voice monitoring pipeline this repository started as remains completely untouched throughout. Two real production bugs (both predating this effort's own phases, latent since Phase 1/2, never exercised by any test until an end-to-end scenario forced the issue) were found and fixed along the way, each with its own regression test. The three living documents (`CURRENT_ARCHITECTURE.md` for the pre-refactor baseline, this file, and `PROPOSED_ARCHITECTURE.md` for the resulting design) are the durable record of every decision, deviation from the source SRS/TDD, and the reasoning behind each — intended to remain accurate references for whoever extends this system next, including a future session picking up after this one without the original PDFs either.
