"""The automation engine (Phase 8): user-defined rules that invoke an
existing registered tool when an ambient event or schedule fires, without
a person in the loop at fire time. Every rule action still executes
through the same `ToolExecutor.invoke` chokepoint as any interactive
call, with `Origin.AMBIENT_RULE`/`Origin.SCHEDULED` -- so the same
authorization policy (AUTO-007: an unattended origin can never satisfy a
confirmation prompt) applies identically, not a parallel, weaker path."""
