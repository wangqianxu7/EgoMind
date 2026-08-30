"""Pack D/E/P/C questions into EyeWO-style streaming conversations."""

from __future__ import annotations

from typing import Any

COGNITIVE = {
    "descriptive": {
        "cognitive_model": "state_estimation",
        "research_question": "What is visible?",
    },
    "explanatory": {
        "cognitive_model": "inverse_model",
        "research_question": "What intent produced this behavior?",
    },
    "predictive": {
        "cognitive_model": "forward_model",
        "research_question": "What will this intent produce next?",
    },
    "counterfactual": {
        "cognitive_model": "intervention_replan",
        "research_question": "How would actions change if the belief changed?",
    },
}


def n_frames(t0: float, t1: float, fps: float) -> int:
    return max(0, int(round((t1 - t0) * fps)))


def pack_item(sample: dict, question: dict, video_path: str, fps: float) -> dict[str, Any]:
    duration = float(sample["clip_duration"])
    ask = float(question["ask_time"])
    answer_t = float(question["earliest_answerable"])
    letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(question["answer_index"])]
    answer_text = f"{letter}. {question['answer']}"

    conversation: list[dict[str, Any]] = []
    pre = n_frames(0.0, ask, fps)
    if pre:
        conversation.append(
            {
                "role": "stream",
                "num_frames": pre,
                "t_start": 0.0,
                "t_end": ask,
                "learn": False,
            }
        )
    conversation.append({"role": "user", "content": question["question"], "time": ask})
    wait = n_frames(ask, answer_t, fps)
    if wait:
        conversation.append(
            {
                "role": "stream",
                "num_frames": wait,
                "t_start": ask,
                "t_end": answer_t,
                "learn": True,
                "expected_action": "WAIT",
            }
        )
    conversation.append(
        {
            "role": "assistant",
            "content": answer_text,
            "time": answer_t,
            "expected_action": "COMMIT",
            "start_time": answer_t,
            "end_time": min(duration, answer_t + 2.0),
        }
    )
    tail = n_frames(answer_t, duration, fps)
    if tail:
        conversation.append(
            {
                "role": "stream",
                "num_frames": tail,
                "t_start": answer_t,
                "t_end": duration,
                "learn": False,
            }
        )

    return {
        "item_id": question["qid"],
        "cuid": sample["cuid"],
        "vuid": sample["vuid"],
        "video_path": video_path,
        "fps": fps,
        "duration": duration,
        "clip_start_time": sample["clip_start_time"],
        "query_time": sample["query_time"],
        "gt_goal": sample["gt_goal"],
        "gt_belief": sample["gt_belief"],
        "gt_actions": sample["gt_actions"],
        "task_type": question["task_type"],
        "subtype": question["subtype"],
        "cognitive_model": question["cognitive_model"],
        "research_question": question["research_question"],
        "ask_time": question["ask_time"],
        "earliest_answerable": question["earliest_answerable"],
        "relevant_intervals": question["relevant_intervals"],
        "question": question["question"],
        "choices": question["choices"],
        "answer_index": question["answer_index"],
        "answer": question["answer"],
        "source": question["source"],
        "draft": question["draft"],
        "conversation": conversation,
        "response_clip": [[interval[0], interval[1]] for interval in question["relevant_intervals"]],
    }
