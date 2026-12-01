"""
R4.4.7 User Feedback & Review Queue
- Attaches thumbs up (1) / thumbs down (0) feedback to LangSmith traces.
- Routes thumbs-down sessions automatically to review_queue.jsonl so they can
  be reviewed and promoted into new golden-set test cases.
"""

import json
import time
import uuid
from typing import Dict, Any, List, Optional

from .config import TRACES_DIR, GOLDEN_DATASETS_DIR, REPORTS_DIR
from .compat import Client, IS_LIVE_LANGSMITH


def record_user_feedback(
    trace_id: str,
    session_id: str,
    score: int,
    comment: str = "",
    user_query: str = "",
    bot_reply: str = "",
) -> Dict[str, Any]:
    """
    Attaches thumbs up (score=1) or thumbs down (score=0) to a trace.
    Bad sessions (score=0) are queued in review_queue.jsonl.
    """
    if score not in (0, 1):
        raise ValueError("score must be 1 (thumbs up) or 0 (thumbs down)")

    feedback_id = str(uuid.uuid4())[:8]
    label = "thumbs_up" if score == 1 else "thumbs_down"

    synced_cloud = False
    if IS_LIVE_LANGSMITH:
        try:
            Client().create_feedback(
                run_id=trace_id,
                key="user_feedback",
                score=score,
                comment=comment or label,
            )
            synced_cloud = True
        except Exception:
            pass

    record = {
        "feedback_id": feedback_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trace_id": trace_id,
        "session_id": session_id,
        "score": score,
        "label": label,
        "comment": comment,
        "synced_langsmith_cloud": synced_cloud,
    }

    with open(TRACES_DIR / "user_feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if score == 0:
        review_item = {
            "review_id": f"rev_{feedback_id}",
            "status": "PENDING_REVIEW",
            "trace_id": trace_id,
            "session_id": session_id,
            "user_query": user_query,
            "bot_reply": bot_reply,
            "comment": comment,
            "timestamp": record["timestamp"],
        }
        with open(TRACES_DIR / "review_queue.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(review_item, ensure_ascii=False) + "\n")

    return record


def get_review_queue() -> List[Dict[str, Any]]:
    path = TRACES_DIR / "review_queue.jsonl"
    if not path.exists():
        return []
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    items.append(json.loads(line))
                except Exception:
                    continue
    return items


def promote_to_golden_set(review_id: str, expected_output: Dict[str, Any], dataset_name: str = "smart_semsar_intent_golden_set") -> bool:
    """Promotes a reviewed bad session into a golden-set test case."""
    queue = get_review_queue()
    target = next((x for x in queue if x.get("review_id") == review_id), None)
    if not target:
        return False

    ds_path = GOLDEN_DATASETS_DIR / f"{dataset_name}.json"
    existing = []
    if ds_path.exists():
        with open(ds_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    existing.append({
        "id": f"promoted_{review_id}",
        "input": target.get("user_query", ""),
        "expected": expected_output,
        "source_trace_id": target.get("trace_id"),
    })
    with open(ds_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    return True


def seed_5_feedback_events(sample_trace_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """R4.4.7 Acceptance Target: creates 5 feedback events attached to traces (3 up, 2 down -> review list)."""
    tids = sample_trace_ids or [str(uuid.uuid4()) for _ in range(5)]
    events = [
        (tids[0], "sess_001", 1, "Exact match in New Cairo", "عايز شقة 3 غرف في التجمع", "لقينا 3 شقق في التجمع الخامس"),
        (tids[1], "sess_002", 1, "Helpful installment calculation", "الأقساط الشهرية كام؟", "القسط الشهري 25000 جنيه"),
        (tids[2], "sess_003", 0, "Missed Franco-Arabic budget 5m", "3ayez sha2a fi zayed b 5m", "ممكن توضح الميزانية؟"),
        (tids[3], "sess_004", 1, "Fast 3D staging preview", "افرشلي السكيتش 3D", "تم تجهيز التصميم 3D"),
        (tids[4], "sess_005", 0, "Returned wrong district", "عايز شقة في المعادي", "دي شقق في الشروق"),
    ]
    recorded = []
    for tid, sid, sc, cmt, uq, br in events:
        recorded.append(record_user_feedback(tid, sid, sc, cmt, uq, br))

    summary = {
        "total_feedback_events": len(recorded),
        "thumbs_up": sum(1 for r in recorded if r["score"] == 1),
        "thumbs_down": sum(1 for r in recorded if r["score"] == 0),
        "review_queue_count": len(get_review_queue()),
        "events": recorded,
    }
    with open(REPORTS_DIR / "r4_user_feedback_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
