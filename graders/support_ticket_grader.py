from __future__ import annotations

from typing import Any

from tasks.catalog import TaskSpec


class SupportTicketGrader:
    def grade(self, task: TaskSpec, extracted_fields: dict[str, Any], step_count: int) -> float:
        expected = task.expected
        score = 0.0

        classification = extracted_fields.get("classification")
        if classification == expected["classification"]:
            score += 0.18
        elif isinstance(classification, str) and classification in expected["classification"]:
            score += 0.08

        if extracted_fields.get("subcategory") == expected["subcategory"]:
            score += 0.12

        if extracted_fields.get("priority") == expected["priority"]:
            score += 0.14
        elif self._priority_distance(extracted_fields.get("priority"), expected["priority"]) == 1:
            score += 0.07

        escalation = extracted_fields.get("escalate")
        escalation_team = extracted_fields.get("escalation_team")
        if escalation == expected["escalate"]:
            score += 0.12
            if expected["escalate"] and escalation_team == expected["escalation_team"]:
                score += 0.08
            elif not expected["escalate"] and not escalation_team:
                score += 0.04

        response_score = self._score_response(task, extracted_fields.get("response_text", ""))
        score += 0.22 * response_score

        if extracted_fields.get("resolution_status") == expected["resolution_status"]:
            score += 0.08

        all_core_done = (
            extracted_fields.get("classification") == expected["classification"]
            and extracted_fields.get("priority") == expected["priority"]
            and extracted_fields.get("escalate") == expected["escalate"]
            and extracted_fields.get("resolution_status") == expected["resolution_status"]
        )
        if all_core_done and extracted_fields.get("finalized"):
            score += 0.04

        if step_count <= task.ideal_steps:
            score += 0.02
        else:
            overshoot = min(step_count - task.ideal_steps, max(task.max_steps - task.ideal_steps, 1))
            score += max(0.0, 0.02 * (1.0 - overshoot / max(task.max_steps - task.ideal_steps, 1)))

        bounded = min(max(score, 0.001), 0.999)
        return round(bounded, 4)

    def _score_response(self, task: TaskSpec, response_text: str) -> float:
        if not response_text:
            return 0.0

        text = response_text.lower()
        required_hits = sum(1 for keyword in task.response_requirements if keyword.lower() in text)
        forbidden_hits = sum(1 for keyword in task.response_forbidden_terms if keyword.lower() in text)
        bonus_hits = sum(1 for keyword in task.response_bonus_terms if keyword.lower() in text)

        required_score = required_hits / max(len(task.response_requirements), 1)
        bonus_score = 0.15 * (bonus_hits / max(len(task.response_bonus_terms), 1)) if task.response_bonus_terms else 0.0
        penalty = 0.25 * (forbidden_hits / max(len(task.response_forbidden_terms), 1)) if task.response_forbidden_terms else 0.0
        tone_bonus = 0.1 if any(term in text for term in ["sorry", "understand", "thanks", "appreciate"]) else 0.0

        return min(max(required_score + bonus_score + tone_bonus - penalty, 0.0), 1.0)

    def _priority_distance(self, proposed: str | None, expected: str) -> int:
        ordered = ["low", "medium", "high", "critical"]
        if proposed not in ordered or expected not in ordered:
            return 99
        return abs(ordered.index(proposed) - ordered.index(expected))
