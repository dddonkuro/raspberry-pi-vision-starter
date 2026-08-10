"""Principal identity and the tool-call policy decision (SEC-001, SEC-004..006).

``check()`` is a total function over (principal, tool metadata, policy
settings): every combination reaches exactly one of DENY / CONFIRM / ALLOW,
and the ordering is deliberate -- deny beats confirm, confirm beats allow,
and the default when nothing else matches is the most restrictive branch
reached (based on TDD §6.1 Listing 2, with three corrections -- see the
comments at each point below where this diverges from that listing; the
third, AUTO-007's unattended-origin/risk-level interaction, was found
while building Phase 8, not Phase 1).
Nothing about this depends on what the model said; it runs identically
regardless of how a tool call was proposed (SEC-006).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tools.base import ToolMetadata


class Origin(StrEnum):
    """Where a tool call originated. An unattended origin can never satisfy
    a confirmation prompt itself (AUTO-007) -- see ``check()`` below.
    """

    USER_INTERACTIVE = "user_interactive"
    SCHEDULED = "scheduled"
    AMBIENT_RULE = "ambient_rule"


@dataclass(frozen=True)
class Principal:
    user_id: str
    scopes: frozenset[str] = field(default_factory=frozenset)
    origin: Origin = Origin.USER_INTERACTIVE


class Decision(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str | None = None
    strong: bool = False  # HOME-005: HIGH/CRITICAL risk needs stronger confirmation


@dataclass(frozen=True)
class PolicySettings:
    allow_critical: bool = False  # SEC-004: CRITICAL tools denied unless explicitly enabled
    confirm_ttl_s: float = 120.0  # TDD §15 settings surface: policy.confirm_ttl_s
    strong_confirm_ttl_s: float = 60.0  # TDD §15: policy.strong_confirm_ttl_s (HIGH/CRITICAL)


def check(principal: "Principal", metadata: "ToolMetadata", policy: PolicySettings) -> PolicyDecision:
    from ..tools.base import RiskLevel

    if not set(metadata.permissions) <= principal.scopes:
        return PolicyDecision(Decision.DENY, reason="missing_scope")

    if metadata.risk_level is RiskLevel.CRITICAL and not policy.allow_critical:
        return PolicyDecision(Decision.DENY, reason="critical_disabled")

    # Phase 8 correction: originally only checked `requires_confirmation`,
    # but a HIGH/CRITICAL-risk tool that happens to declare
    # requires_confirmation=False (legal per ToolMetadata -- the two flags
    # are independent) would fall through this check and reach the
    # HIGH/CRITICAL branch below, which always resolves to CONFIRM. An
    # unattended origin can never answer that CONFIRM (AUTO-007), so it
    # would sit as an orphaned pending_action nobody can redeem --
    # effectively a silent failure dressed up as "pending". This never
    # manifested through Phase 7 because every tool built so far is
    # LOW/MEDIUM risk; it became a real gap the moment Phase 8's
    # AutomationEngine started dispatching tool calls with
    # Origin.SCHEDULED/AMBIENT_RULE for the first time. Checking risk_level
    # here too closes it: any reason an unattended call would have reached
    # CONFIRM now denies outright instead.
    if principal.origin is not Origin.USER_INTERACTIVE and (
        metadata.requires_confirmation or metadata.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    ):
        return PolicyDecision(Decision.DENY, reason="unattended_confirmation")

    if metadata.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
        # CRITICAL only reaches here once policy.allow_critical has already
        # let it past the DENY above -- it must still never resolve straight
        # to ALLOW (HOME-005: "must never be inferred from ambiguous
        # context"). Treating it like HIGH here closes a gap in the TDD's
        # own §6.1 listing, where an enabled CRITICAL tool with
        # read_only=True and requires_confirmation=False would otherwise
        # fall through to a bare ALLOW.
        return PolicyDecision(Decision.CONFIRM, strong=True)

    # Deliberately NOT "or not metadata.read_only" here, unlike the TDD's
    # §6.1 Listing 2. That would make every write confirm unconditionally,
    # which contradicts the TDD's own worked example (§14.1:
    # "reminder.create{...} LOW allow (own-data write)") -- a write is a
    # write, but SEC-005 asks for confirmation on "state-changing OR
    # sensitive" actions, not automatically both. A tool's own
    # requires_confirmation flag (which its author sets honestly per the
    # SRS §19 Definition-of-Done: "declares accurate ... confirmation
    # requirement") plus risk_level are the intended signals; read_only
    # alone is not a third, silently-stricter one.
    if metadata.requires_confirmation:
        return PolicyDecision(Decision.CONFIRM, strong=False)

    return PolicyDecision(Decision.ALLOW)
