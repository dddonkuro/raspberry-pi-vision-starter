"""The composition root for the tool-calling agent runtime.

One place where registry -> audit -> confirmation -> executor -> runtime
(and reminder/calendar/email persistence) get wired together (NFR-006,
NFR-008 -- no globals, no hidden wiring). Call once per process.

Reminder tools (and the calendar/email providers' shared HTTP client) need
a place to run, and that place is ``AgentRuntime``'s own asyncio loop (see
``reminders/scheduler.py``'s module docstring for why) -- so the build
order here matters: the registry and ``AgentRuntime`` are built first so
the runtime's loop exists, then everything that binds to that loop is
constructed, then their tools are registered into the *same* registry
object the executor already holds a reference to. Registering more tools
into a ``ToolRegistry`` after a ``ToolExecutor``/``AgentRuntime`` is
already built is safe -- ``ToolRegistry.register()`` just mutates a dict
the executor looks up by name at call time, and nothing calls a tool
before ``build_agent_runtime`` returns.

The returned ``ReminderScheduler`` still needs ``on_fire`` wired to
something that can actually speak, and ``.start()`` called -- both left to
the caller (``guardian.py``) because the thing that can speak
(``RealtimeVoiceAgent``) doesn't exist until *after* this returns (it needs
the ``AgentRuntime`` built here first). See guardian.py's
``ChildSafetyMonitor.__init__``.

Calendar and email tool *registration* share one gate: if
GOOGLE_CLIENT_ID/SECRET/TOKEN_ENCRYPTION_KEY aren't all configured, neither
is registered (the system stays fully functional otherwise -- NFR-003,
the same "optional capability" pattern this codebase already uses for
voice/VOICE_AVAILABLE). *Authorization* is separate and independent per
service, though: the OAuth client credentials are shared, but each service
is its own row in ``oauth_token`` (keyed by provider -- see
integrations/gmail.py's module docstring), completed via its own
``calendar-auth``/``email-auth`` command. So it's normal and expected for
only one of the two to actually work at call time if the user has only run
one setup command -- the other's tools are registered but every call fails
fast with AUTH_EXPIRED ("has never been authorized") until its own setup
command runs, per ``TokenStore.get_access_token``'s per-provider check.

File/document tools have their own, independent gate: registered only if
``FILE_ALLOWED_ROOTS`` is configured (SEC-007's deny-by-default -- an
empty/unset allow-list means no file access, not unrestricted access).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from ..files.scoped_fs import ScopedFileSystem
from ..integrations.gmail import GmailProvider
from ..integrations.google_calendar import GoogleCalendarProvider
from ..integrations.oauth import TokenStore
from ..reminders.scheduler import ReminderScheduler
from ..reminders.store import ReminderStore
from ..security.audit import AuditWriter
from ..security.authorization import PolicySettings
from ..security.confirmation import PendingActionStore
from ..tools.calendar import (
    CancelEventTool,
    CheckAvailabilityTool,
    CreateEventTool,
    FindEventsTool,
    ListEventsTool,
    UpdateEventTool,
)
from ..tools.documents import CreatePdfTool, CreatePowerPointTool, CreateWordTool
from ..tools.email import DraftEmailTool, ReadEmailTool, SearchEmailTool, SendEmailTool
from ..tools.example_time import CurrentTimeTool
from ..tools.files import ListFilesTool, ReadFileTool
from ..tools.registry import ToolRegistry
from ..tools.automation import AutomationContext, CreateRuleTool, DeleteRuleTool, ListRulesTool
from ..tools.reminders import CancelReminderTool, CreateReminderTool, ListRemindersTool, UpdateReminderTool
from ..tools.vision import (
    CurrentSceneTool,
    DescribeSceneTool,
    DetectedObjectsTool,
    RecentEventsTool,
    SearchVisualMemoryTool,
    VisionMemoryContext,
)
from ..tools.web import WebSearchTool
from .executor import ToolExecutor
from .runtime import AgentRuntime

if TYPE_CHECKING:
    from openai import OpenAI

    from ..config import Settings
    from ..multi_camera import CameraWorker

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentComponents:
    agent_runtime: AgentRuntime
    reminder_scheduler: ReminderScheduler
    # Set to None/None/None at this point -- the EventProcessor/
    # AmbientEventStore/VisualObservationStore it needs to hold don't exist
    # yet (see tools/vision.py's VisionMemoryContext docstring). The caller
    # (guardian.py) fills them in once build_ambient_layer/build_memory_layer
    # run.
    vision_context: VisionMemoryContext
    # Same late-binding shape as vision_context, for the AutomationRuleStore/
    # AutomationEngine build_automation_layer constructs later (see
    # tools/automation.py's AutomationContext docstring).
    automation_context: AutomationContext


def build_agent_runtime(
    settings: "Settings", client: "OpenAI", camera_workers: "dict[str, CameraWorker] | None" = None
) -> AgentComponents:
    registry = ToolRegistry()
    registry.register(WebSearchTool(client, settings))
    # Worked example tool (docs/ADDING_A_TOOL.md) -- registered here to
    # prove it's reachable through the real composition root, not just in
    # isolation in a test. It requires "system.read", a scope the voice
    # agent's principal doesn't hold, so RealtimeVoiceAgent's
    # scope-filtered tool announcement (TOOL-004) naturally keeps it
    # unreachable from voice without any special-casing -- see
    # tools/example_time.py's docstring.
    registry.register(CurrentTimeTool())

    # A sibling of the monitoring event log directory (e.g.
    # artifacts/assistant/ next to artifacts/events/) rather than a new
    # Settings field -- see PROPOSED_ARCHITECTURE.md "Audit storage
    # location" for why.
    assistant_dir = Path(settings.monitoring.event_log_directory).parent / "assistant"
    audit = AuditWriter(assistant_dir)
    pending_store = PendingActionStore(assistant_dir)

    policy = PolicySettings(allow_critical=False)
    executor = ToolExecutor(registry, audit, pending_store, policy)
    agent_runtime = AgentRuntime(executor)

    reminder_store = ReminderStore(assistant_dir)
    reminder_scheduler = ReminderScheduler(reminder_store, agent_runtime.loop)
    registry.register(CreateReminderTool(reminder_store, reminder_scheduler))
    registry.register(ListRemindersTool(reminder_store))
    registry.register(UpdateReminderTool(reminder_store, reminder_scheduler))
    registry.register(CancelReminderTool(reminder_store, reminder_scheduler))

    _register_google_tools(registry, settings, assistant_dir)
    _register_file_tools(registry, settings)

    vision_context = VisionMemoryContext()
    registry.register(CurrentSceneTool(vision_context))
    registry.register(DetectedObjectsTool(vision_context))
    registry.register(SearchVisualMemoryTool(vision_context))
    registry.register(RecentEventsTool(vision_context))
    registry.register(DescribeSceneTool(settings, camera_workers or {}))

    # Registered last so every action tool an automation rule might
    # reference (reminder.*, calendar.*, email.*, files.*, vision.*, ...)
    # already exists in the registry -- CreateRuleTool looks action_tool up
    # by name against this exact registry instance.
    automation_context = AutomationContext()
    registry.register(CreateRuleTool(automation_context, registry, policy))
    registry.register(ListRulesTool(automation_context))
    registry.register(DeleteRuleTool(automation_context))

    return AgentComponents(
        agent_runtime=agent_runtime, reminder_scheduler=reminder_scheduler,
        vision_context=vision_context, automation_context=automation_context,
    )


def _build_token_store(settings: "Settings", assistant_dir: Path) -> TokenStore | None:
    if not (settings.google_client_id and settings.google_client_secret and settings.token_encryption_key):
        LOGGER.info(
            "Google-backed tools (calendar, email) not registered: GOOGLE_CLIENT_ID/"
            "GOOGLE_CLIENT_SECRET/TOKEN_ENCRYPTION_KEY are not all configured."
        )
        return None
    try:
        return TokenStore(assistant_dir, settings.token_encryption_key.encode("utf-8"))
    except ValueError as exc:
        # Malformed TOKEN_ENCRYPTION_KEY (not a valid Fernet key) -- degrade
        # gracefully rather than crashing the whole assistant over a
        # misconfigured optional capability (NFR-003).
        LOGGER.warning("Google-backed tools not registered: invalid TOKEN_ENCRYPTION_KEY (%s).", exc)
        return None


def _register_google_tools(registry: ToolRegistry, settings: "Settings", assistant_dir: Path) -> None:
    token_store = _build_token_store(settings, assistant_dir)
    if token_store is None:
        return

    # httpx.AsyncClient() doesn't bind to a specific event loop at
    # construction (only lazily, on first request) -- safe to construct
    # here even though it'll only ever actually be used from calls made on
    # agent_runtime's loop (every provider method is only ever awaited
    # from inside ToolExecutor.invoke). Shared between Calendar and Gmail
    # (both are just Google REST APIs); not explicitly closed, since this
    # lives for the process lifetime like the app's other long-lived
    # resources (camera workers, DB connections).
    http_client = httpx.AsyncClient()

    calendar_provider = GoogleCalendarProvider(
        http_client, token_store, settings.google_client_id, settings.google_client_secret
    )
    registry.register(ListEventsTool(calendar_provider))
    registry.register(FindEventsTool(calendar_provider))
    registry.register(CheckAvailabilityTool(calendar_provider))
    registry.register(CreateEventTool(calendar_provider))
    registry.register(UpdateEventTool(calendar_provider))
    registry.register(CancelEventTool(calendar_provider))

    email_provider = GmailProvider(
        http_client, token_store, settings.google_client_id, settings.google_client_secret
    )
    registry.register(SearchEmailTool(email_provider))
    registry.register(ReadEmailTool(email_provider))
    registry.register(DraftEmailTool(email_provider))
    registry.register(SendEmailTool(email_provider))


def _register_file_tools(registry: ToolRegistry, settings: "Settings") -> None:
    if not settings.allowed_file_roots:
        LOGGER.info("File/document tools not registered: FILE_ALLOWED_ROOTS is not configured.")
        return

    fs = ScopedFileSystem(settings.allowed_file_roots)
    registry.register(ListFilesTool(fs))
    registry.register(ReadFileTool(fs))
    registry.register(CreateWordTool(fs))
    registry.register(CreatePowerPointTool(fs))
    registry.register(CreatePdfTool(fs))
