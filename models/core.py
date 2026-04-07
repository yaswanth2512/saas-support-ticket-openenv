from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ActionType = Literal[
    "analyze_ticket",
    "classify_ticket",
    "assign_priority",
    "draft_response",
    "decide_escalation",
    "update_resolution",
    "finalize_ticket",
]


class TicketRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    company_name: str
    plan_tier: str
    monthly_recurring_revenue: int
    sla_tier: str
    contact_name: str
    contact_role: str
    contact_timezone: str
    product_area: str
    customer_sentiment: str
    created_at: str
    subject: str
    description: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    prior_interactions: list[str] = Field(default_factory=list)
    internal_signals: list[str] = Field(default_factory=list)


class SupportAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: ActionType
    rationale: str = Field(default="", max_length=1200)
    classification: str | None = None
    subcategory: str | None = None
    priority: Literal["low", "medium", "high", "critical"] | None = None
    response_text: str | None = None
    escalate: bool | None = None
    escalation_team: str | None = None
    resolution_status: str | None = None


class RewardModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""


class EnvironmentState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task_name: str
    difficulty: Literal["easy", "medium", "hard"]
    step_count: int
    max_steps: int
    done: bool
    current_stage: str
    last_action_error: str | None = None
    completed_checkpoints: list[str] = Field(default_factory=list)
    action_history: list[str] = Field(default_factory=list)
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class SupportObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env_name: str = "saas_support_ticket_env"
    task_name: str
    objective: str
    difficulty: Literal["easy", "medium", "hard"]
    ticket: TicketRecord
    workflow_stage: str
    allowed_actions: list[ActionType]
    step_count: int
    remaining_steps: int
    last_action_error: str | None = None
    current_summary: str
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    completion_status: dict[str, bool] = Field(default_factory=dict)
    final_score_hint: str
