"""Session-based conversation memory and follow-up query rewriting."""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


FOLLOW_UP_PATTERNS = [
    r"^(what|how)\s+about\b",
    r"^and\s+",
    r"^also\b",
    r"\b(it|its|that|this|those|these|them|their)\b",
    r"^(what|is|are|can|does)\s+(if|the fee|the rate|the limit|there any|i)\b",
    r"^(for\s+)?(senior citizens?|luxe|metal|neo|self[- ]employed|salaried)\??$",
    r"^after\s+\d+\s+(months?|days?|years?)\??$",
    r"^within\s+\d+\s+(months?|days?|years?)\??$",
]

DOMAIN_ANCHORS = {
    "fixed_deposit": ["fixed deposit", "fd", "tenure", "maturity", "tds", "15g", "15h"],
    "upi": ["upi", "pin reset", "auto-reversal", "reversal", "cooling period", "u69"],
    "credit_card": ["credit card", "neo", "luxe", "metal", "annual fee", "cashback", "lounge", "mad", "forex"],
    "savings": ["savings account", "zero balance", "atm", "imps", "neft", "rtgs", "debit card"],
    "personal_loan": ["personal loan", "foreclosure", "prepayment", "part-prepayment", "cibil", "emi", "processing fee"],
    "kyc": ["kyc", "video kyc", "v-kyc", "ovd", "aadhaar", "pan", "dormant", "fraud", "zero liability"],
}


@dataclass
class Turn:
    question: str
    standalone_query: str
    answer: str
    categories: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class ConversationMemory:
    """Thread-safe in-memory conversation store with TTL and max-turn cap.

    IMPORTANT: Conversation history is strictly used to resolve elliptical
    follow-up queries (e.g., "What about senior citizens?") into standalone
    retrieval queries — NEVER as an alternative source of financial facts.
    """

    def __init__(self, max_turns: int = 8, ttl_seconds: int = 3600) -> None:
        self._store: Dict[str, List[Turn]] = defaultdict(list)
        self._lock = threading.Lock()
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds

    def _prune_expired(self, conversation_id: str) -> None:
        now = time.time()
        turns = self._store.get(conversation_id, [])
        self._store[conversation_id] = [t for t in turns if (now - t.timestamp) <= self.ttl_seconds]

    def get_history(self, conversation_id: Optional[str]) -> List[Turn]:
        if not conversation_id:
            return []
        with self._lock:
            self._prune_expired(conversation_id)
            return list(self._store.get(conversation_id, []))

    def add_turn(
        self,
        conversation_id: str,
        question: str,
        standalone_query: str,
        answer: str,
        categories: Optional[List[str]] = None,
    ) -> None:
        with self._lock:
            self._prune_expired(conversation_id)
            self._store[conversation_id].append(
                Turn(
                    question=question,
                    standalone_query=standalone_query,
                    answer=answer,
                    categories=categories or [],
                )
            )
            if len(self._store[conversation_id]) > self.max_turns:
                self._store[conversation_id] = self._store[conversation_id][-self.max_turns :]

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._store.pop(conversation_id, None) is not None

    def rewrite_follow_up(self, question: str, conversation_id: Optional[str]) -> str:
        """Convert an elliptical follow-up into a standalone retrieval query."""
        history = self.get_history(conversation_id)
        if not history:
            return question

        q_clean = question.strip()
        q_lower = q_clean.lower()

        # If the user already explicitly mentions a product anchor and isn't short/elliptical, keep as-is
        has_explicit_anchor = any(
            kw in q_lower for kws in DOMAIN_ANCHORS.values() for kw in kws
        )
        word_count = len(q_clean.split())
        looks_like_followup = any(re.search(pat, q_lower) for pat in FOLLOW_UP_PATTERNS)

        if (looks_like_followup and not has_explicit_anchor) or (word_count <= 5 and not has_explicit_anchor):
            last_turn = history[-1]
            # Anchor using the previous standalone query so multi-turn chains stay coherent
            context_ref = last_turn.standalone_query
            return f"{context_ref} — Follow-up: {q_clean}"

        # Special case: card tier switch like "What about the Metal card?"
        if re.match(r"^(what|how)\s+about\b", q_lower) and word_count <= 8:
            last_turn = history[-1]
            return f"{last_turn.standalone_query} — Follow-up comparison: {q_clean}"

        return q_clean
