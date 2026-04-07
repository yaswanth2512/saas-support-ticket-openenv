from __future__ import annotations

from hashlib import sha1
from typing import Any

from graders.support_ticket_grader import SupportTicketGrader
from models.core import EnvironmentState, RewardModel, SupportAction, SupportObservation
from tasks.catalog import get_task, list_tasks


class CustomerSupportTicketEnv:
    env_name = "saas_support_ticket_env"

    def __init__(self, task_name: str = "easy_billing_proration"):
        self._episode_counter = 0
        self._grader = SupportTicketGrader()
        self.task_name = task_name
        self.task = get_task(task_name)
        self._state = self._build_initial_state()
        self._last_reward = RewardModel(value=0.0, rationale="Environment initialized.")

    def reset(self, task_name: str | None = None) -> SupportObservation:
        if task_name is not None:
            self.task_name = task_name
            self.task = get_task(task_name)
        self._episode_counter += 1
        self._state = self._build_initial_state()
        self._state.episode_id = f"{self.task_name}-episode-{self._episode_counter:04d}"
        self._last_reward = RewardModel(value=0.0, rationale="Episode reset.")
        return self._build_observation()

    def step(self, action: SupportAction | dict[str, Any]) -> tuple[SupportObservation, float, bool, dict[str, Any]]:
        if isinstance(action, dict):
            action = SupportAction.model_validate(action)

        if self._state.done:
            observation = self._build_observation()
            reward = RewardModel(
                value=0.0,
                components={"terminal_penalty": 0.0},
                rationale="Episode already completed.",
            )
            return observation, reward.value, True, self._info(reward)

        self._state.step_count += 1
        action_signature = self._action_signature(action)
        reward_components: dict[str, float] = {}
        error: str | None = None

        if action_signature in self._state.action_history:
            reward_components["repeat_penalty"] = -0.08

        try:
            self._apply_action(action, reward_components)
        except ValueError as exc:
            error = str(exc)
            reward_components["invalid_action_penalty"] = -0.12

        reward_components["efficiency_penalty"] = -0.01 * max(self._state.step_count - 1, 0)
        self._state.action_history.append(action_signature)
        self._state.last_action_error = error

        if self._state.step_count >= self.task.max_steps and not self._state.done:
            self._state.done = True
            self._state.current_stage = "max_steps_reached"

        final_score = self._grader.grade(self.task, self._state.extracted_fields, self._state.step_count)
        progress_reward = self._progress_reward()
        reward_value = min(max(progress_reward + sum(reward_components.values()), 0.0), 1.0)
        reward = RewardModel(
            value=round(reward_value, 4),
            components={k: round(v, 4) for k, v in reward_components.items()},
            rationale=f"Progress score={progress_reward:.2f}, final score={final_score:.2f}.",
        )
        self._last_reward = reward
        observation = self._build_observation()
        return observation, reward.value, self._state.done, self._info(reward)

    def state(self) -> EnvironmentState:
        return self._state.model_copy(deep=True)

    def close(self) -> None:
        return None

    @staticmethod
    def available_tasks() -> list[str]:
        return list_tasks()

    def grade(self) -> float:
        return self._grader.grade(self.task, self._state.extracted_fields, self._state.step_count)

    def _build_initial_state(self) -> EnvironmentState:
        return EnvironmentState(
            episode_id=f"{self.task_name}-episode-0000",
            task_name=self.task.name,
            difficulty=self.task.difficulty,
            step_count=0,
            max_steps=self.task.max_steps,
            done=False,
            current_stage=self.task.initial_stage,
            completed_checkpoints=[],
            action_history=[],
            extracted_fields={},
            notes=[],
        )

    def _build_observation(self) -> SupportObservation:
        completion_status = {
            "analysis_complete": "analysis" in self._state.completed_checkpoints,
            "classification_set": "classification" in self._state.completed_checkpoints,
            "priority_set": "priority" in self._state.completed_checkpoints,
            "escalation_decided": "escalation" in self._state.completed_checkpoints,
            "response_drafted": "response" in self._state.completed_checkpoints,
            "resolution_updated": "resolution" in self._state.completed_checkpoints,
            "finalized": "finalized" in self._state.completed_checkpoints,
        }
        return SupportObservation(
            task_name=self.task.name,
            objective=self.task.objective,
            difficulty=self.task.difficulty,
            ticket=self.task.ticket.model_copy(deep=True),
            workflow_stage=self._state.current_stage,
            allowed_actions=self._allowed_actions(),
            step_count=self._state.step_count,
            remaining_steps=max(self.task.max_steps - self._state.step_count, 0),
            last_action_error=self._state.last_action_error,
            current_summary=self._summary_text(),
            extracted_fields=self._state.extracted_fields.copy(),
            notes=list(self._state.notes),
            completion_status=completion_status,
            final_score_hint="High scores require correctness across classification, priority, escalation, response quality, resolution tracking, and efficiency.",
        )

    def _allowed_actions(self) -> list[str]:
        if self._state.done:
            return []
        return [
            "analyze_ticket",
            "classify_ticket",
            "assign_priority",
            "decide_escalation",
            "draft_response",
            "update_resolution",
            "finalize_ticket",
        ]

    def _summary_text(self) -> str:
        extracted = self._state.extracted_fields
        return (
            f"Task {self.task.name} is in stage '{self._state.current_stage}'. "
            f"Known fields: classification={extracted.get('classification')}, "
            f"priority={extracted.get('priority')}, escalate={extracted.get('escalate')}, "
            f"resolution_status={extracted.get('resolution_status')}."
        )

    def _info(self, reward: RewardModel) -> dict[str, Any]:
        return {
            "reward_model": reward.model_dump(),
            "state": self._state.model_dump(),
            "score": self.grade(),
            "available_tasks": self.available_tasks(),
        }

    def _apply_action(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        action_type = action.action_type
        if action_type == "analyze_ticket":
            self._handle_analysis(action, reward_components)
        elif action_type == "classify_ticket":
            self._handle_classification(action, reward_components)
        elif action_type == "assign_priority":
            self._handle_priority(action, reward_components)
        elif action_type == "decide_escalation":
            self._handle_escalation(action, reward_components)
        elif action_type == "draft_response":
            self._handle_response(action, reward_components)
        elif action_type == "update_resolution":
            self._handle_resolution(action, reward_components)
        elif action_type == "finalize_ticket":
            self._handle_finalize(reward_components)
        else:
            raise ValueError(f"Unsupported action type: {action_type}")

    def _handle_analysis(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        rationale = action.rationale.strip().lower()
        if not rationale:
            raise ValueError("Analysis requires a rationale summarizing the ticket signals.")
        hits = sum(1 for keyword in self.task.analysis_keywords if keyword.lower() in rationale)
        self._state.notes.append(action.rationale.strip())
        if "analysis" not in self._state.completed_checkpoints:
            self._state.completed_checkpoints.append("analysis")
            reward_components["analysis_reward"] = 0.04 + min(hits, 3) * 0.03
        else:
            reward_components["repeat_analysis_penalty"] = -0.03
        self._state.current_stage = "analysis_complete"

    def _handle_classification(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        if not action.classification or not action.subcategory:
            raise ValueError("Classification and subcategory are both required.")
        self._state.extracted_fields["classification"] = action.classification
        self._state.extracted_fields["subcategory"] = action.subcategory
        expected = self.task.expected
        if action.classification == expected["classification"]:
            reward_components["classification_reward"] = 0.16
        elif action.classification in expected["classification"]:
            reward_components["classification_reward"] = 0.07
        else:
            reward_components["classification_reward"] = -0.02

        if action.subcategory == expected["subcategory"]:
            reward_components["subcategory_reward"] = 0.08
        else:
            reward_components["subcategory_reward"] = -0.01

        self._mark_checkpoint("classification")
        self._state.current_stage = "classification_complete"

    def _handle_priority(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        if not action.priority:
            raise ValueError("Priority is required for assign_priority.")
        self._state.extracted_fields["priority"] = action.priority
        expected_priority = self.task.expected["priority"]
        if action.priority == expected_priority:
            reward_components["priority_reward"] = 0.14
        else:
            distance = self._priority_distance(action.priority, expected_priority)
            reward_components["priority_reward"] = 0.07 if distance == 1 else -0.02
        self._mark_checkpoint("priority")
        self._state.current_stage = "priority_complete"

    def _handle_escalation(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        if action.escalate is None:
            raise ValueError("Escalation decision must set escalate to true or false.")
        self._state.extracted_fields["escalate"] = action.escalate
        self._state.extracted_fields["escalation_team"] = action.escalation_team
        expected = self.task.expected
        if action.escalate == expected["escalate"]:
            reward_components["escalation_reward"] = 0.12
            if action.escalate and action.escalation_team == expected["escalation_team"]:
                reward_components["escalation_team_reward"] = 0.08
            elif not action.escalate and not action.escalation_team:
                reward_components["escalation_team_reward"] = 0.03
            else:
                reward_components["escalation_team_reward"] = -0.02
        else:
            reward_components["escalation_reward"] = -0.03
        self._mark_checkpoint("escalation")
        self._state.current_stage = "escalation_decided"

    def _handle_response(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        if not action.response_text or not action.response_text.strip():
            raise ValueError("draft_response requires response_text.")
        text = action.response_text.strip()
        self._state.extracted_fields["response_text"] = text
        text_lower = text.lower()
        required_hits = sum(1 for keyword in self.task.response_requirements if keyword.lower() in text_lower)
        forbidden_hits = sum(1 for keyword in self.task.response_forbidden_terms if keyword.lower() in text_lower)
        bonus_hits = sum(1 for keyword in self.task.response_bonus_terms if keyword.lower() in text_lower)
        reward_components["response_reward"] = min(required_hits * 0.05 + bonus_hits * 0.02, 0.22) - forbidden_hits * 0.08
        self._mark_checkpoint("response")
        self._state.current_stage = "response_drafted"

    def _handle_resolution(self, action: SupportAction, reward_components: dict[str, float]) -> None:
        if not action.resolution_status:
            raise ValueError("update_resolution requires resolution_status.")
        self._state.extracted_fields["resolution_status"] = action.resolution_status
        expected = self.task.expected["resolution_status"]
        reward_components["resolution_reward"] = 0.10 if action.resolution_status == expected else -0.01
        self._mark_checkpoint("resolution")
        self._state.current_stage = "resolution_updated"

    def _handle_finalize(self, reward_components: dict[str, float]) -> None:
        required = {"classification", "priority", "escalation", "response", "resolution"}
        completed = set(self._state.completed_checkpoints)
        missing = required - completed
        self._state.extracted_fields["finalized"] = True
        self._mark_checkpoint("finalized")
        self._state.done = True
        if missing:
            reward_components["premature_finalize_penalty"] = -0.08
            self._state.current_stage = "closed_incomplete"
        else:
            reward_components["finalize_reward"] = 0.10
            self._state.current_stage = "closed_complete"

    def _mark_checkpoint(self, name: str) -> None:
        if name not in self._state.completed_checkpoints:
            self._state.completed_checkpoints.append(name)

    def _progress_reward(self) -> float:
        score = self.grade()
        checkpoint_bonus = 0.01 * len(self._state.completed_checkpoints)
        return min(score + checkpoint_bonus, 0.92)

    def _priority_distance(self, proposed: str, expected: str) -> int:
        ordered = ["low", "medium", "high", "critical"]
        return abs(ordered.index(proposed) - ordered.index(expected))

    def _action_signature(self, action: SupportAction) -> str:
        return sha1(action.model_dump_json(exclude_none=False).encode("utf-8")).hexdigest()
