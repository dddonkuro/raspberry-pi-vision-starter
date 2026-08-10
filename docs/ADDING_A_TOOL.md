# Adding a Tool

This walks through adding a new tool to the assistant's tool-calling framework, using the real example shipped in [`src/vision_ai/tools/example_time.py`](../src/vision_ai/tools/example_time.py) — a trivial `system.current_time` tool that needs no external provider or configuration, so the mechanics are the whole story.

**The point of this framework (TOOL-008): adding a tool means adding a file.** Nothing in `agent/executor.py`, `agent/runtime.py`, or `tools/registry.py` changes. The only place you touch outside the new tool's own file is `agent/composition.py`, where it gets registered.

## 1. Write the tool

```python
# src/vision_ai/tools/example_time.py
from __future__ import annotations

from datetime import datetime, timezone

from .base import AssistantTool, RiskLevel, ToolArgs, ToolMetadata, ToolResult


class CurrentTimeArgs(ToolArgs):
    """No inputs needed -- an empty args model is a legitimate/common case."""


class CurrentTimeTool(AssistantTool):
    args_model = CurrentTimeArgs

    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="system.current_time",
            description="Get the current date and time (UTC).",
            category="system",
            read_only=True,
            requires_confirmation=False,
            permissions=("system.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=2.0,
        )

    async def execute(self) -> ToolResult:
        now = datetime.now(timezone.utc)
        text = now.strftime("%A, %B %d, %Y at %H:%M UTC")
        return ToolResult(success=True, data={"iso8601": now.isoformat()}, message=text)
```

Every tool has exactly two pieces:

- **`args_model`** — a `ToolArgs` subclass (a Pydantic model). This is what gets validated *before* your tool ever runs (`ToolExecutor` stage 2) — malformed input never reaches `execute()`. Name a field in `sensitive_fields: ClassVar[frozenset[str]] = frozenset({"password"})` if a field should be fingerprinted rather than stored verbatim in the audit trail (SEC-008) — `CurrentTimeArgs` has nothing sensitive, so it doesn't override the default empty set.
- **`metadata`** — a `ToolMetadata` instance declaring, honestly, what the tool does and what it's allowed to do. This is read by the authorization policy (`security/authorization.check`) on every single call — not just at registration — so getting it right matters more than getting `execute()` right.

### Choosing metadata values

| Field | How to choose it |
|---|---|
| `name` | `<category>.<verb_object>`, dotted, lowercase, stable forever once shipped (TDD §5.3) |
| `read_only` | `False` the moment the tool changes anything outside itself — sending, writing, deleting, controlling a device |
| `requires_confirmation` | `True` for anything a user would be annoyed to have happen without being asked first, even if `read_only` |
| `permissions` | The scope(s) from SRS §10.1 (or a new one, if this is a genuinely new capability domain) a `Principal` must hold |
| `risk_level` | `LOW`/`MEDIUM` for most things; `HIGH` for anything physically or financially consequential; `CRITICAL` only for things that must be denied by default (SRS §10.2) |
| `timeout_s` | How long you're willing to let this block before the executor kills it and returns `ErrorCode.TIMEOUT` |
| `max_retries` | Must stay `0` if `read_only=False` — `ToolMetadata` raises at construction time if you get this backwards |

You never need to touch risk/confirmation/permission *enforcement* code — `security/authorization.check()` already handles every combination (see `tests/test_security_authorization.py` for the full decision matrix). You just describe the tool honestly; the policy engine decides what happens.

If your tool sets `requires_confirmation=True` (or `risk_level` is `HIGH`/`CRITICAL`), also override `confirmation_summary(self, **kwargs) -> str`. The default (`f"Run {name} with {kwargs!r}?"`) is what gets spoken/shown to the user when the executor suspends the call — nobody can meaningfully agree to that. See `tools/calendar.py`'s `CreateEventTool.confirmation_summary` for a real example (`"Create \"Team sync\" on Mon Aug 10 at 3:00 PM?"`). The user's answer is handled entirely by the framework: `ToolExecutor.redeem()`/`decline()` run or discard the call using the exact arguments already validated at the first call, never a re-derived set (TDD §6.2) — your `execute()` doesn't need to know confirmation happened at all.

## 2. Register it

One line, in `agent/composition.py`:

```python
from ..tools.example_time import CurrentTimeTool
# ...
registry.register(CurrentTimeTool())
```

That's the entire integration. `ToolRegistry.register()` rejects a duplicate name immediately (at startup, not at call time), and `ToolExecutor` resolves tools by name out of the registry — there's no separate list anywhere else that also needs updating.

## 3. Test it

Two things are worth testing directly against your tool (not through the whole voice pipeline):

```python
@pytest.mark.asyncio
async def test_current_time_tool_via_registry_and_executor(audit_writer) -> None:
    registry = ToolRegistry()
    registry.register(CurrentTimeTool())
    executor = ToolExecutor(registry, audit_writer, PolicySettings())
    principal = Principal(user_id="u", scopes=frozenset({"system.read"}), origin=Origin.USER_INTERACTIVE)

    result = await executor.invoke(
        ToolCallRequest(tool_name="system.current_time", args={}, principal=principal)
    )
    assert result.success is True
```

This is the same pattern every tool test in `tests/test_tools_*.py` follows: build a fresh `ToolRegistry`, register just the tool under test, run it through a real `ToolExecutor` (not a mock of it — the executor's validate/authorize/audit stages are exactly what you want exercised), and assert on the `ToolResult`.

The full suite (`tests/test_adding_a_tool_example.py`) also asserts the tool is reachable through the real `agent/composition.build_agent_runtime()` — proving it's actually wired in, not just working in isolation.

## 4. Making it reachable from the voice agent

As of Phase 2, this needs **no code change at all** — `RealtimeVoiceAgent._tool_definitions()` announces (and `_execute_tool()` dispatches) every tool in the registry whose `permissions` are a subset of the voice agent's principal's `scopes` (see `realtime_agent.py`'s `_principal`), automatically. Since OpenAI's Realtime API doesn't allow dots in function names, a registry name like `reminder.create` is announced to the model as `reminder_create` and mapped back on dispatch — an implementation detail you don't need to think about when adding a tool.

The one thing that *does* gate voice-reachability is **scope**: if your new tool declares a `permissions` scope the voice principal doesn't already hold (e.g. a hypothetical new `calendar.write`), add that scope to `self._principal`'s `scopes` in `RealtimeVoiceAgent.__init__`. Until you do, the tool is registered, tested, and callable by any other caller (a scheduled job, an automation, a future text interface) — it just isn't offered to the voice session. `system.current_time` (this guide's example) is deliberately left ungranted (`system.read` isn't in the voice principal's scopes) to demonstrate exactly this: registered and fully working, but not voice-reachable, with no special-casing anywhere — scope is the only switch.
