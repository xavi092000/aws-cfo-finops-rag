"""Conservative, bounded follow-up context. No extra LLM call or prior facts."""
import re

MARKER = "Previous confirmed question (context only):"
FOLLOW = re.compile(r"^(?:what about\b|how about\b|and (?:for|the|what|in)\b|"
                    r"et (?:pour|le|la|les|en)\b|qu.en est.il\b)", re.I)
SCOPE = re.compile(r"^(?:only |use |using |use only |using only |the )?"
                   r"(?:products?|internal)(?: dataset| scope)?[.!?]?$", re.I)


def resolve_followup(transcript, history):
    """Return (request shown to user, context_used), never silently change period."""
    q = transcript.strip()
    if not history or len(q) > 180:
        return q, False
    last = history[-1]
    prev = last.get("question", "")
    if (not isinstance(prev, str) or not prev.strip() or len(prev) > 2000
            or prev.startswith(MARKER)):
        return q, False
    clarification = last.get("behavior") == "clarify" and SCOPE.fullmatch(q)
    follow = FOLLOW.match(q)
    if not clarification and not follow:
        return q, False
    # Previous user question only, never prior generated claims or answer.
    return (f"{MARKER}\n{prev}\nCurrent user follow-up (answer this request only; "
            f"retain relevant context from the previous question):\n{q}", True)
