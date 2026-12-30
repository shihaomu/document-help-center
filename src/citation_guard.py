import re

CITATION_RE = re.compile(
    r"\[(CARD-\d{4}|CONF-\d{3}|(?:HC|OD|OBS)-\d{3}(?:::C\d{3})?|GRP-\d{4}(?:::[0-9]+-[0-9]+)?)\]"
)
INTERNAL_PATH_RE = re.compile(
    r"`?(?:/workspace|/Users|/home/box)/[^\s\"\'\`，。；：、）】>\]]*`?"
)


def extract_citations(text: str) -> list[str]:
    return CITATION_RE.findall(text or "")


def sanitize_internal_paths(text: str) -> str:
    """Strip/redact any internal box or local machine filesystem paths."""
    if not text:
        return text
    cleaned = INTERNAL_PATH_RE.sub("内部文档库", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def is_refusal_text(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    # Strong full-refusal opening
    if re.match(r"^(?:证据不足|当前知识库无法回答|无法回答该问题|未检索到)", t):
        return True
    # Short refusal without cited substantive facts
    refusal_phrases = ("证据不足", "无法回答该问题", "未检索到", "当前知识库无法回答")
    if any(k in t for k in refusal_phrases):
        if len(t) <= 80 and not extract_citations(t):
            return True
    return False


def validate_and_fix_citations(
    answer: str,
    valid_ids: set[str],
    primary_ids: list[str],
    force_refusal: bool = False,
) -> dict:
    """Remove unknown IDs without assigning evidence the model did not cite."""
    sanitized = sanitize_internal_paths(answer or "")
    raw_cites = extract_citations(sanitized)
    removed = []

    def _replace(match: re.Match) -> str:
        cid = match.group(1)
        if cid in valid_ids:
            return match.group(0)
        removed.append(cid)
        return ""

    cleaned = CITATION_RE.sub(_replace, sanitized)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"（\s*）|\(\s*\)", "", cleaned)
    cleaned = cleaned.strip()

    final_cites = extract_citations(cleaned)
    return {
        "answer": cleaned,
        "original_cites": raw_cites,
        "removed_cites": removed,
        "final_cites": final_cites,
        "appended_fallback": False,
    }
