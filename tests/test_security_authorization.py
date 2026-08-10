from __future__ import annotations

import pytest

from vision_ai.security.authorization import Decision, Origin, Principal, PolicySettings, check
from vision_ai.tools.base import RiskLevel, ToolMetadata


def _meta(**overrides) -> ToolMetadata:
    defaults = dict(
        name="test.tool",
        description="d",
        category="test",
        read_only=True,
        requires_confirmation=False,
        permissions=("web.read",),
        risk_level=RiskLevel.LOW,
    )
    defaults.update(overrides)
    return ToolMetadata(**defaults)


def _principal(**overrides) -> Principal:
    defaults = dict(user_id="u", scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE)
    defaults.update(overrides)
    return Principal(**defaults)


@pytest.mark.parametrize(
    "meta_kwargs,principal_kwargs,expected_decision,expected_reason",
    [
        # Missing scope always denies, regardless of risk.
        ({}, {"scopes": frozenset()}, Decision.DENY, "missing_scope"),
        # LOW risk, read-only, in-scope -> ALLOW.
        ({}, {}, Decision.ALLOW, None),
        # CRITICAL denied while policy.allow_critical is False.
        ({"risk_level": RiskLevel.CRITICAL}, {}, Decision.DENY, "critical_disabled"),
        # Unattended (scheduled/ambient) call to a confirmation-requiring tool is denied, not silently allowed.
        (
            {"requires_confirmation": True},
            {"origin": Origin.SCHEDULED},
            Decision.DENY,
            "unattended_confirmation",
        ),
        (
            {"requires_confirmation": True},
            {"origin": Origin.AMBIENT_RULE},
            Decision.DENY,
            "unattended_confirmation",
        ),
        # HIGH risk always confirms (strong), even if not explicitly marked requires_confirmation.
        ({"risk_level": RiskLevel.HIGH}, {}, Decision.CONFIRM, None),
        # requires_confirmation=True on a LOW-risk read-only tool still confirms.
        ({"requires_confirmation": True}, {}, Decision.CONFIRM, None),
        # A LOW/MEDIUM-risk write with requires_confirmation=False still
        # ALLOWs -- read_only is not itself a confirmation trigger (TDD
        # §14.1's own reminder.create example is exactly this case; see the
        # comment in security/authorization.check for why this deviates
        # from the TDD's §6.1 Listing 2).
        ({"read_only": False, "requires_confirmation": False}, {}, Decision.ALLOW, None),
        # ...but a write that IS marked requires_confirmation still confirms.
        ({"read_only": False, "requires_confirmation": True}, {}, Decision.CONFIRM, None),
    ],
)
def test_policy_matrix(meta_kwargs, principal_kwargs, expected_decision, expected_reason) -> None:
    decision = check(_principal(**principal_kwargs), _meta(**meta_kwargs), PolicySettings(allow_critical=False))
    assert decision.decision is expected_decision
    if expected_reason is not None:
        assert decision.reason == expected_reason


def test_critical_allowed_when_policy_enables_it() -> None:
    decision = check(_principal(), _meta(risk_level=RiskLevel.CRITICAL), PolicySettings(allow_critical=True))
    # Still not a free pass -- CRITICAL falls through to the HIGH-risk strong-confirm branch.
    assert decision.decision is Decision.CONFIRM
    assert decision.strong is True


def test_high_risk_confirmation_is_strong() -> None:
    decision = check(_principal(), _meta(risk_level=RiskLevel.HIGH), PolicySettings())
    assert decision.decision is Decision.CONFIRM
    assert decision.strong is True


def test_low_risk_confirmation_is_not_strong() -> None:
    decision = check(_principal(), _meta(requires_confirmation=True), PolicySettings())
    assert decision.decision is Decision.CONFIRM
    assert decision.strong is False


def test_unattended_origin_denies_high_risk_even_without_requires_confirmation_flag() -> None:
    """Phase 8 correction: a HIGH/CRITICAL-risk tool that (legally, per
    ToolMetadata) declares requires_confirmation=False must still DENY for
    an unattended origin, not fall through to the HIGH/CRITICAL branch's
    CONFIRM -- an automation rule can never answer that prompt (AUTO-007),
    so CONFIRM there would be an orphaned pending_action, not a real
    pending state. Contrast with test_high_risk_confirmation_is_strong,
    same metadata, USER_INTERACTIVE origin: reaches CONFIRM correctly.
    """
    decision = check(
        _principal(origin=Origin.AMBIENT_RULE),
        _meta(risk_level=RiskLevel.HIGH, requires_confirmation=False),
        PolicySettings(),
    )
    assert decision.decision is Decision.DENY
    assert decision.reason == "unattended_confirmation"


def test_unattended_origin_denies_enabled_critical_even_without_requires_confirmation_flag() -> None:
    decision = check(
        _principal(origin=Origin.SCHEDULED),
        _meta(risk_level=RiskLevel.CRITICAL, requires_confirmation=False),
        PolicySettings(allow_critical=True),
    )
    assert decision.decision is Decision.DENY
    assert decision.reason == "unattended_confirmation"


def test_deny_beats_confirm_ordering() -> None:
    """A CRITICAL, confirmation-requiring tool called with a missing scope
    must DENY on the scope check, not fall through to a weaker branch."""
    decision = check(
        _principal(scopes=frozenset()),
        _meta(risk_level=RiskLevel.CRITICAL, requires_confirmation=True),
        PolicySettings(allow_critical=True),
    )
    assert decision.decision is Decision.DENY
    assert decision.reason == "missing_scope"


