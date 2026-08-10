"""VOICE_PRINCIPAL_SCOPES -- the actual scope set RealtimeVoiceAgent grants
its principal (not a test-controlled synthetic one). A regression here
(e.g. a future tool category added to composition.py but forgotten here)
would silently make that tool unreachable from voice -- registered,
tested, working, but never announced -- so it's worth locking down
directly rather than only through the generic dispatch-mechanism tests.
"""
from __future__ import annotations

from vision_ai.realtime_agent import VOICE_PRINCIPAL_SCOPES


def test_includes_every_scope_a_registered_tool_declares() -> None:
    expected = {
        "web.read",
        "reminder.read", "reminder.write",
        "calendar.read", "calendar.write",
        "email.read", "email.write", "email.send",
        "files.read", "documents.write",
        "vision.read",
        "automation.read", "automation.write",
    }
    assert VOICE_PRINCIPAL_SCOPES == expected


def test_does_not_include_system_read() -> None:
    """system.current_time (docs/ADDING_A_TOOL.md's worked example) is
    deliberately left ungranted to demonstrate scope-gated voice exposure."""
    assert "system.read" not in VOICE_PRINCIPAL_SCOPES
