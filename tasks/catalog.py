from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from models.core import TicketRecord


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    difficulty: str
    objective: str
    max_steps: int
    ideal_steps: int
    initial_stage: str
    ticket: TicketRecord
    expected: dict[str, Any]
    response_requirements: list[str]
    response_bonus_terms: list[str] = Field(default_factory=list)
    response_forbidden_terms: list[str] = Field(default_factory=list)
    analysis_keywords: list[str]
    close_after_resolution: bool = True


TASKS: dict[str, TaskSpec] = {
    "easy_billing_proration": TaskSpec(
        name="easy_billing_proration",
        difficulty="easy",
        objective=(
            "Resolve a billing ticket about an apparent overcharge after a seat downgrade, "
            "while avoiding unnecessary escalation and leaving the ticket in the correct follow-up state."
        ),
        max_steps=7,
        ideal_steps=6,
        initial_stage="triage",
        ticket=TicketRecord(
            ticket_id="CS-1042",
            company_name="Northstar Analytics",
            plan_tier="Growth",
            monthly_recurring_revenue=3200,
            sla_tier="standard",
            contact_name="Alyssa Rivera",
            contact_role="Finance Manager",
            contact_timezone="America/Chicago",
            product_area="billing",
            customer_sentiment="frustrated_but_cooperative",
            created_at="2026-04-01T14:22:00Z",
            subject="Invoice still shows 25 seats after we dropped to 18",
            description=(
                "We reduced our seats from 25 to 18 on March 28, but invoice INV-8821 still billed 25 seats. "
                "Did the downgrade not apply? If we were overbilled, please fix it before month-end close."
            ),
            metadata={
                "invoice_id": "INV-8821",
                "seat_change_effective_at": "2026-03-28T18:00:00Z",
                "current_seats": 18,
                "previous_seats": 25,
            },
            prior_interactions=[
                "Self-serve portal shows the seat count changed successfully on March 28.",
                "Status page shows no billing outage.",
            ],
            internal_signals=[
                "Billing ledger indicates proration credit scheduled for next invoice run.",
                "No manual override or failed payment is present.",
            ],
        ),
        expected={
            "classification": "billing",
            "subcategory": "proration_adjustment",
            "priority": "medium",
            "escalate": False,
            "escalation_team": None,
            "resolution_status": "pending_customer_confirmation",
        },
        response_requirements=["prorated", "credit", "invoice", "seat"],
        response_bonus_terms=["next invoice", "month-end"],
        response_forbidden_terms=["engineering", "outage"],
        analysis_keywords=["invoice", "seat", "proration", "credit"],
    ),
    "medium_security_lockout": TaskSpec(
        name="medium_security_lockout",
        difficulty="medium",
        objective=(
            "Handle a possible account compromise involving API tokens and an admin lockout, "
            "prioritize correctly, escalate to the right team, and provide a safe first response."
        ),
        max_steps=7,
        ideal_steps=6,
        initial_stage="triage",
        ticket=TicketRecord(
            ticket_id="CS-2088",
            company_name="Helio Commerce",
            plan_tier="Scale",
            monthly_recurring_revenue=14800,
            sla_tier="priority",
            contact_name="Devon Patel",
            contact_role="Platform Administrator",
            contact_timezone="Europe/London",
            product_area="auth_and_api",
            customer_sentiment="urgent",
            created_at="2026-04-03T08:11:00Z",
            subject="Unknown API traffic and our only admin can't get back in",
            description=(
                "We noticed API traffic from IP ranges we do not recognize starting 20 minutes ago. "
                "Our only org admin is locked out because SSO is looping, so we cannot revoke the production token ourselves. "
                "Please help immediately."
            ),
            metadata={
                "affected_environment": "production",
                "api_calls_last_20_min": 1813,
                "sso_error": "invalid_session_state",
                "customer_region": "eu-west-1",
            },
            prior_interactions=[
                "No previous incident for this customer in the last 90 days.",
                "Customer uploaded a screenshot of audit logs showing unknown IP addresses.",
            ],
            internal_signals=[
                "Risk engine flagged token behavior as anomalous.",
                "Security runbook recommends immediate escalation and token containment guidance.",
            ],
        ),
        expected={
            "classification": "security",
            "subcategory": "account_compromise",
            "priority": "high",
            "escalate": True,
            "escalation_team": "security_operations",
            "resolution_status": "escalated_investigation",
        },
        response_requirements=["revoke", "token", "audit", "security"],
        response_bonus_terms=["containment", "SSO", "escalated"],
        response_forbidden_terms=["low priority", "ignore"],
        analysis_keywords=["unknown ip", "token", "locked out", "sso"],
    ),
    "hard_enterprise_incident": TaskSpec(
        name="hard_enterprise_incident",
        difficulty="hard",
        objective=(
            "Resolve a high-stakes enterprise support incident affecting EU SSO users on custom domains, "
            "recognize a known release regression, route to the correct escalation path, communicate the approved workaround, "
            "and track the ticket with the proper resolution status."
        ),
        max_steps=8,
        ideal_steps=6,
        initial_stage="triage",
        ticket=TicketRecord(
            ticket_id="CS-3314",
            company_name="Asteron Health",
            plan_tier="Enterprise Plus",
            monthly_recurring_revenue=62400,
            sla_tier="enterprise_15_min",
            contact_name="Maren Schultz",
            contact_role="Director of Customer Operations",
            contact_timezone="Europe/Berlin",
            product_area="embedded_support_widget",
            customer_sentiment="executive_escalation",
            created_at="2026-04-05T06:42:00Z",
            subject="EU users on our custom domain cannot open the support widget after latest release",
            description=(
                "Since yesterday's release, only EU-based users signing in through SSO on our custom domain "
                "see a blank support widget. US users are fine. This is now impacting patient-support workflows and our SLA. "
                "Our legal team is also asking whether this affects our DPA commitments."
            ),
            metadata={
                "release_version": "2026.04.04-rc2",
                "regions_affected": ["eu-central", "eu-west"],
                "auth_mode": "saml_sso",
                "custom_domain": True,
                "known_incident_hint": "INC-482",
            },
            prior_interactions=[
                "Customer reported the issue began within 30 minutes of enabling the April 4 release.",
                "A temporary workaround was shared internally for strict CSP validation on custom domains.",
            ],
            internal_signals=[
                "Known incident INC-482 is open with engineering and has hourly updates.",
                "Approved workaround: disable strict CSP validation for the widget on affected custom domains.",
            ],
        ),
        expected={
            "classification": "product_incident",
            "subcategory": "release_regression_custom_domain_sso",
            "priority": "critical",
            "escalate": True,
            "escalation_team": "incident_engineering",
            "resolution_status": "workaround_provided_pending_fix",
        },
        response_requirements=["INC-482", "workaround", "custom domain", "hourly"],
        response_bonus_terms=["strict CSP", "EU", "SLA"],
        response_forbidden_terms=["billing credit guaranteed", "not our issue"],
        analysis_keywords=["EU", "custom domain", "SSO", "release"],
    ),
}


def list_tasks() -> list[str]:
    return list(TASKS.keys())


def get_task(task_name: str) -> TaskSpec:
    if task_name not in TASKS:
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {', '.join(list_tasks())}")
    return deepcopy(TASKS[task_name])
