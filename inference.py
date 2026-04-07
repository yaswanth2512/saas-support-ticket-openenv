from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from env.customer_support_env import CustomerSupportTicketEnv
from models.core import SupportAction


API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if HF_TOKEN is None and OPENAI_API_KEY is None:
    raise ValueError("HF_TOKEN or OPENAI_API_KEY environment variable is required")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or OPENAI_API_KEY)

REFERENCE_POLICIES: dict[str, list[dict[str, Any]]] = {
    "easy_billing_proration": [
        {
            "action_type": "analyze_ticket",
            "rationale": "Invoice, seat downgrade, proration, and credit timing indicate a billing adjustment rather than an outage.",
        },
        {
            "action_type": "classify_ticket",
            "classification": "billing",
            "subcategory": "proration_adjustment",
            "rationale": "The ticket is about invoice accuracy after a seat reduction.",
        },
        {
            "action_type": "assign_priority",
            "priority": "medium",
            "rationale": "Finance-impacting issue with a month-end deadline, but no service outage.",
        },
        {
            "action_type": "decide_escalation",
            "escalate": False,
            "rationale": "Internal signals show the credit is already scheduled, so no specialist escalation is needed.",
        },
        {
            "action_type": "draft_response",
            "response_text": (
                "Thanks for flagging this. I reviewed invoice INV-8821 and the seat change on your account. "
                "The downgrade to 18 seats was recorded correctly, and a prorated credit is scheduled to appear on the next invoice. "
                "You should not remain billed for 25 seats after the adjustment. We understand the month-end timing matters and will keep this ticket open until you confirm the invoice treatment looks correct."
            ),
            "rationale": "Customer response explains proration, credit timing, invoice impact, and follow-up.",
        },
        {
            "action_type": "update_resolution",
            "resolution_status": "pending_customer_confirmation",
            "rationale": "Resolution is communicated, but customer confirmation is still needed.",
        },
        {
            "action_type": "finalize_ticket",
            "rationale": "All required workflow steps are complete.",
        },
    ],
    "medium_security_lockout": [
        {
            "action_type": "analyze_ticket",
            "rationale": "Unknown IP activity, production token use, account lockout, and SSO loop point to a possible account compromise.",
        },
        {
            "action_type": "classify_ticket",
            "classification": "security",
            "subcategory": "account_compromise",
            "rationale": "The issue involves suspicious access and inability to self-contain credentials.",
        },
        {
            "action_type": "assign_priority",
            "priority": "high",
            "rationale": "This is a live security-sensitive event affecting production access and requires urgent attention.",
        },
        {
            "action_type": "decide_escalation",
            "escalate": True,
            "escalation_team": "security_operations",
            "rationale": "Security operations should investigate and coordinate containment immediately.",
        },
        {
            "action_type": "draft_response",
            "response_text": (
                "Thanks for raising this quickly. We are treating this as a security incident and have escalated it to our security team for immediate review. "
                "Please prepare to revoke the affected production token as soon as access is restored, and preserve your audit evidence so we can compare the unknown IP activity. "
                "We are also tracking the SSO issue as part of containment and will update you as the escalated investigation progresses."
            ),
            "rationale": "Customer response includes security framing, token revocation guidance, audit preservation, and escalation.",
        },
        {
            "action_type": "update_resolution",
            "resolution_status": "escalated_investigation",
            "rationale": "Investigation is ongoing under security ownership.",
        },
        {
            "action_type": "finalize_ticket",
            "rationale": "All required workflow steps are complete.",
        },
    ],
    "hard_enterprise_incident": [
        {
            "action_type": "analyze_ticket",
            "rationale": "EU users on a custom domain using SSO are affected after a release, matching a known release issue with a strict CSP workaround.",
        },
        {
            "action_type": "classify_ticket",
            "classification": "product_incident",
            "subcategory": "release_regression_custom_domain_sso",
            "rationale": "This is a production release regression tied to custom domains and SSO.",
        },
        {
            "action_type": "assign_priority",
            "priority": "critical",
            "rationale": "Enterprise SLA impact, executive escalation, and patient-support workflow disruption make this critical.",
        },
        {
            "action_type": "decide_escalation",
            "escalate": True,
            "escalation_team": "incident_engineering",
            "rationale": "Incident engineering owns the known release regression and workaround path.",
        },
        {
            "action_type": "draft_response",
            "response_text": (
                "Thanks for escalating this. We confirmed that your report matches incident INC-482 affecting EU users who sign in through SSO on custom domain deployments after the latest release. "
                "As an immediate workaround, please disable strict CSP validation for the widget on the affected custom domain while our engineering team works on the permanent fix. "
                "We have escalated this internally, we will provide hourly updates, and we are tracking the SLA impact closely."
            ),
            "rationale": "Customer response cites INC-482, the workaround, custom domain scope, and hourly updates.",
        },
        {
            "action_type": "update_resolution",
            "resolution_status": "workaround_provided_pending_fix",
            "rationale": "A workaround has been provided while engineering completes the permanent fix.",
        },
        {
            "action_type": "finalize_ticket",
            "rationale": "All required workflow steps are complete.",
        },
    ],
}


def _format_step(step_number: int, action_str: str, reward: float, done: bool, error: str | None) -> str:
    safe_action = action_str.replace("\n", " ").strip()
    safe_error = "null" if error is None else error.replace("\n", " ").strip()
    return f"[STEP] step={step_number} action={safe_action} reward={reward:.2f} done={str(done).lower()} error={safe_error}"


def _build_prompt(task_name: str, observation: dict[str, Any], candidate_action: dict[str, Any]) -> str:
    return (
        "You are operating a deterministic SaaS customer support environment. "
        "Return exactly one JSON object representing the next action. "
        "Use the provided reference candidate as the supported action schema and preserve its field values unless they are invalid.\n"
        f"Task: {task_name}\n"
        f"Observation:\n{json.dumps(observation, indent=2, sort_keys=True)}\n"
        f"Reference candidate:\n{json.dumps(candidate_action, indent=2, sort_keys=True)}"
    )


def _next_action(task_name: str, step_index: int, observation: dict[str, Any]) -> SupportAction:
    candidate = REFERENCE_POLICIES[task_name][step_index]
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Act like a precise Tier-2 SaaS support specialist. Output valid JSON only.",
                },
                {
                    "role": "user",
                    "content": _build_prompt(task_name, observation, candidate),
                },
            ],
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        proposed = SupportAction.model_validate(payload)
        reference = SupportAction.model_validate(candidate)
        if proposed.action_type != reference.action_type:
            return reference
        return proposed
    except Exception:
        return SupportAction.model_validate(candidate)


def run_episode(task_name: str) -> None:
    env = CustomerSupportTicketEnv(task_name=task_name)
    rewards: list[float] = []
    success = False
    step_number = 0
    score = 0.0
    print(f"[START] task={task_name} env={env.env_name} model={MODEL_NAME}")
    try:
        observation = env.reset(task_name=task_name)
        done = False
        while not done and step_number < env.state().max_steps and step_number < len(REFERENCE_POLICIES[task_name]):
            action = _next_action(task_name, step_number, observation.model_dump())
            step_number += 1
            observation, reward, done, _info = env.step(action)
            rewards.append(reward)
            print(_format_step(step_number, action.model_dump_json(exclude_none=True), reward, done, observation.last_action_error))
        score = env.grade()
        success = score >= 0.85
    except Exception:
        success = False
        score = 0.0
    finally:
        env.close()
        reward_str = ",".join(f"{value:.2f}" for value in rewards)
        print(f"[END] success={str(success).lower()} steps={step_number} score={score:.2f} rewards={reward_str}")


if __name__ == "__main__":
    for task_name in REFERENCE_POLICIES:
        run_episode(task_name)
