import re

CITATION_RE = re.compile(r"\[(CARD-\d{4}|CONF-\d{3}|(?:HC|OD|OBS)-\d{3}(?:::C\d{3})?)\]")


def extract_citations(text: str) -> list[str]:
    return CITATION_RE.findall(text or "")


def is_refusal_text(text: str) -> bool:
    return any(k in (text or "") for k in ["证据不足", "无法回答", "不包含", "未检索到", "没有相关"])


def validate_and_fix_citations(
    answer: str,
    valid_ids: set[str],
    primary_ids: list[str],
    force_refusal: bool = False,
) -> dict:
    """
    Deterministic post-generation citation validator:
      1. Strips any bracketed citation ID not present in retrieved valid_ids.
      2. For non-refusal answers with zero remaining valid citations, appends
         grounded primary retrieved IDs so every answer carries traceable sources.
    """
    raw_cites = extract_citations(answer)
    if force_refusal or is_refusal_text(answer):
        return {
            "answer": answer,
            "original_cites": raw_cites,
            "removed_cites": [],
            "final_cites": raw_cites,
            "appended_fallback": False,
        }

    removed = []

    def _replace(match: re.Match) -> str:
        cid = match.group(1)
        if cid in valid_ids:
            return match.group(0)
        removed.append(cid)
        return ""

    cleaned = CITATION_RE.sub(_replace, answer)
    # Clean up stray empty punctuation / double spaces left by removed tags
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"（\s*）|\(\s*\)", "", cleaned)
    cleaned = cleaned.strip()

    final_cites = extract_citations(cleaned)
    appended = False
    if not final_cites:
        grounded = [pid for pid in primary_ids if pid in valid_ids][:2]
        if grounded:
            tags = "".join(f"[{pid}]" for pid in grounded)
            cleaned = f"{cleaned} {tags}"
            final_cites = extract_citations(cleaned)
            appended = True

    return {
        "answer": cleaned,
        "original_cites": raw_cites,
        "removed_cites": removed,
        "final_cites": final_cites,
        "appended_fallback": appended,
    }
