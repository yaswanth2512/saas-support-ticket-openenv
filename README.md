---
title: SaaS Support Ticket OpenEnv
sdk: docker
app_port: 8000
tags:
  - openenv
---

# SaaS Support Ticket OpenEnv

`saas_support_ticket_env` is a production-style OpenEnv environment for training and evaluating agents on realistic SaaS customer support workflows. The environment simulates the work a human support specialist performs while triaging tickets, assigning priority, drafting customer responses, deciding escalation paths, and tracking resolution outcomes.

## Environment Overview

This environment models the daily work of a B2B SaaS support team handling business-critical issues:

- Billing questions that require accurate interpretation of account changes and customer communication.
- Security-sensitive incidents that need containment guidance and the right escalation path.
- Enterprise product incidents that combine SLA pressure, release regressions, known workarounds, and stakeholder risk.

The design is deterministic and suitable for reinforcement learning, evaluation, and benchmark-style inference. No random sampling is used in ticket state or grading.

## Real-World Motivation

SaaS support is a high-leverage operational workflow where AI agents can help with:

- Faster first-response times.
- More consistent triage quality.
- Reliable escalation routing.
- Better ticket hygiene and resolution tracking.

The environment intentionally includes realistic ambiguity and constraints such as proration logic, security containment, known incidents, executive pressure, and improper escalation penalties.

## Action Space Definition

The environment accepts a typed `SupportAction` Pydantic model with these workflow actions:

- `analyze_ticket`: Add an internal reasoning note summarizing the key signals.
- `classify_ticket`: Set `classification` and `subcategory`.
- `assign_priority`: Set ticket priority as `low`, `medium`, `high`, or `critical`.
- `decide_escalation`: Set `escalate` and, when needed, `escalation_team`.
- `draft_response`: Write the external customer response text.
- `update_resolution`: Set `resolution_status`.
- `finalize_ticket`: Close the workflow once the ticket has been properly handled.

## Observation Space Definition

Each observation is a typed `SupportObservation` Pydantic model containing:

- Task metadata: task name, objective, difficulty, remaining steps.
- Full ticket context: company, plan, revenue tier, SLA, ticket body, metadata, history, and internal signals.
- Workflow state: current stage, last action error, extracted structured fields, internal notes, and checkpoint completion flags.
- Allowed actions and a summary of current progress.

The environment also maintains a typed `EnvironmentState` model and an internal typed `RewardModel`.

## Reward Design

Rewards are continuous on every step and clipped to `[0.0, 1.0]`.

- Partial progress rewards are given for correct analysis, classification, priority selection, escalation decisions, response coverage, resolution updates, and proper finalization.
- Incorrect or low-quality actions reduce reward.
- Repeated identical actions are penalized.
- Inefficient trajectories receive a growing step penalty.
- Premature finalization is penalized.
- Final task score combines correctness and efficiency through a deterministic grader.

This makes the reward signal dense enough for RL while limiting exploitability through checkpoint deduplication and anti-loop penalties.

## Tasks

Exactly three tasks are included:

1. `easy_billing_proration`
   Objective: Resolve an invoice overcharge concern after a seat downgrade without unnecessary escalation.
   Difficulty: Easy

2. `medium_security_lockout`
   Objective: Handle suspicious API token activity plus admin lockout, give safe guidance, and escalate to security operations.
   Difficulty: Medium

3. `hard_enterprise_incident`
   Objective: Triage a known enterprise release regression affecting EU SSO users on custom domains, provide the approved workaround, and track escalation correctly.
   Difficulty: Hard

## Grading

Each task has a deterministic, reproducible grader that returns a score in `[0.0, 1.0]` based on:

- Correct classification and subcategory.
- Correct priority.
- Correct escalation decision and team.
- Response coverage against required terms and penalties for forbidden terms.
- Correct resolution status.
- Finalization behavior.
- Efficiency relative to the ideal step count.

## Project Structure

```text
.
|-- env/
|-- graders/
|-- models/
|-- server/
|-- tasks/
|-- openenv.yaml
|-- inference.py
|-- Dockerfile
|-- pyproject.toml
`-- README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Local Usage

Run the FastAPI server:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Run the environment directly in Python:

```python
from env.customer_support_env import CustomerSupportTicketEnv
from models.core import SupportAction

env = CustomerSupportTicketEnv("easy_billing_proration")
obs = env.reset()
obs, reward, done, info = env.step(
    SupportAction(
        action_type="classify_ticket",
        classification="billing",
        subcategory="proration_adjustment",
        rationale="Seat downgrade and invoice mismatch indicate a billing proration issue."
    )
)
print(reward, done, info["score"])
```

## Docker Usage

Build:

```bash
docker build -t saas-support-ticket-openenv .
```

Run:

```bash
docker run --rm -p 8000:8000 saas-support-ticket-openenv
```

The container starts a FastAPI app on port `8000` and supports reset pings through `POST /reset`.

## Hugging Face Spaces Deployment

1. Create a new Docker Space on Hugging Face.
2. Add the repository contents to the Space.
3. Ensure the Space metadata includes the `openenv` tag.
4. Build using the provided `Dockerfile`.
5. Confirm the Space is in the Running state.
6. Verify the environment responds to `POST /reset` and `GET /health`.

Recommended Space metadata snippet:

```yaml
tags:
  - openenv
```

## Inference Script

`inference.py` is located in the project root and uses the OpenAI client only.

Required environment variables:

- `API_BASE_URL` with default `https://api.openai.com/v1`
- `MODEL_NAME` with default `gpt-4.1-mini`
- `HF_TOKEN` mandatory with no default
- `LOCAL_IMAGE_NAME` optional and only relevant for `from_docker_image()` workflows; this project does not use it

Run:

```bash
HF_TOKEN=your_token python inference.py
```

The script evaluates all three tasks in one run and prints exactly:

- One `[START]` line
- One `[STEP]` line per environment step
- One `[END]` line in the format `success=<true|false> steps=<n> score=<0.00> rewards=<r1,r2,...,rn>`

## Baseline Scores

The deterministic task graders target these strong-policy reference outcomes:

- `easy_billing_proration`: `0.94`
- `medium_security_lockout`: `0.98`
- `hard_enterprise_incident`: `0.99`

## Validation Notes

The environment provides:

- Typed Pydantic observation, action, and reward models.
- `reset()`, `step()`, and `state()` methods.
- Deterministic tasks and deterministic graders.
- Continuous reward shaping with anti-loop penalties.
- A Dockerized FastAPI runtime with `openenv.yaml`.
