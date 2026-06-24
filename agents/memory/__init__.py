"""Memory subsystem: vector store + recall formatting.

``format_history`` is the single source of truth for turning raw Milvus hit
dicts into the string shown to the LLM. Both the ``recall`` tool (via
MemoryExecutor) and graph ``build_context`` route through it so recall stays
consistent everywhere.
"""
import math
from datetime import datetime, timezone

_ROLE_TAG = {"user": "用户", "assistant": "助手", "system": "系统"}

_QUESTION_MARKERS = ("?", "？", "吗", "怎么", "如何", "为什么", "为啥", "哪")


def score_importance(content: str) -> float:
    """Heuristic 0..1 importance for a message, used at write time.

    Cheap (no LLM): questions and longer messages rank higher. Used by the
    decay re-ranker so recall prefers important + recent turns over old noise.
    """
    c = content or ""
    score = 0.3
    if any(m in c for m in _QUESTION_MARKERS):
        score += 0.2
    if len(c) > 50:
        score += 0.2
    if len(c) > 200:
        score += 0.3
    return min(1.0, score)


def rerank_hits(hits: list, half_life_days: float = 7.0, now=None) -> list:
    """Re-rank vector-search hits by similarity *boosted* by importance & recency.

    ``score = similarity + 0.3 * importance * recency`` where recency decays
    as ``exp(-age_days / half_life_days)``. Similarity dominates (so we don't
    bury a highly-relevant hit); importance+recency break ties and lift
    memorable, recent turns. ``_distance`` carries the metric score from
    Milvus (COSINE → higher is more similar). Tolerates missing fields.
    """
    now = now or datetime.now(timezone.utc)

    def _score(h):
        sim = h.get("_distance")
        if not isinstance(sim, (int, float)):
            sim = 0.5
        imp = h.get("importance")
        imp = 0.5 if imp is None else imp
        recency = 1.0
        created = h.get("created_at")
        if created and half_life_days and half_life_days > 0:
            try:
                ct = datetime.fromisoformat(created)
                if ct.tzinfo is None:
                    ct = ct.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (now - ct).total_seconds() / 86400)
                recency = math.exp(-age_days / half_life_days)
            except Exception:
                pass
        return sim + 0.3 * imp * recency

    return sorted(hits or [], key=_score, reverse=True)


def format_history(items: list) -> str:
    """Format recalled memory hits into a role-marked, deduped, time-sorted string.

    - Sort by ``created_at`` ascending (oldest first) when present, so the LLM
      sees conversation order. Missing timestamps sort to the end stably.
    - Dedupe by (role, content) so repeated messages aren't echoed twice.
    - Skip empty content.
    - Tolerate partial dicts (legacy rows / test fakes that omit fields).
    """
    def _sort_key(h):
        return h.get("created_at") or ""

    seen: set[tuple] = set()
    parts: list[str] = []
    for h in sorted(items or [], key=_sort_key):
        if not isinstance(h, dict):
            # tolerate stray strings from legacy fakes
            content, role = str(h), "user"
        else:
            content = (h.get("content") or "").strip()
            role = h.get("role") or "user"
        if not content:
            continue
        key = (role, content)
        if key in seen:
            continue
        seen.add(key)
        tag = _ROLE_TAG.get(role, role)
        parts.append(f"[{tag}] {content}")
    return "\n".join(parts)


def format_facts(facts: list) -> str:
    """Format recalled user facts into `[长期记忆] ...` lines for the LLM.

    Facts have no role; each becomes one tagged line. Empty content skipped.
    Tolerates both dict hits and bare strings.
    """
    out: list[str] = []
    for f in facts or []:
        content = (f.get("content", "") if isinstance(f, dict) else str(f)).strip()
        if content:
            out.append(f"[长期记忆] {content}")
    return "\n".join(out)


def is_duplicate_fact(new: str, existing: list) -> bool:
    """Cheap dedup for auto-extracted facts: treat the new fact as a duplicate
    if it exactly matches, or is a substring of (or contains) any existing
    fact. Crude but avoids the obvious repeated-store case without a distance
    threshold. Empty new content counts as a duplicate (skip it).
    """
    n = (new or "").strip().lower()
    if not n:
        return True
    for f in existing or []:
        c = (f.get("content", "") if isinstance(f, dict) else str(f)).strip().lower()
        if not c:
            continue
        if n == c or n in c or c in n:
            return True
    return False
