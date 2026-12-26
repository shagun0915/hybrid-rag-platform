"""
Decide which reranked excerpts actually reach the LLM.

Two optional limits, both off by default because each can throw away the
answer: a score cutoff (this reranker's absolute scores are poorly
calibrated, so a correct passage can score near zero) and a word budget
(useful when the provider limits tokens per minute).
"""


def select_context(chunks: list[dict], min_score: float = 0.0, max_words: int = 0) -> list[dict]:
    """`chunks` are best first. The first is always kept, so the model never
    gets an empty context because a limit was set too tight."""
    kept: list[dict] = []
    words = 0
    for chunk in chunks:
        size = len(chunk["content"].split())
        if kept:
            if min_score and (chunk.get("rerank_score") or 0.0) < min_score:
                continue
            if max_words and words + size > max_words:
                continue
        kept.append(chunk)
        words += size
    return kept
