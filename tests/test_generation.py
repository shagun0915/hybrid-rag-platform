"""
Day 3 tests: only `_build_context_block` is pure/testable without a live
DB and a real Anthropic API key. `vector_search` needs a real pgvector
connection, and `generate_answer` needs a real API call — both are
exercised manually via /query, not in this offline test suite.
"""

from app.services.generation.answer import _build_context_block


def test_build_context_block_numbers_excerpts_in_order():
    chunks = [
        {"filename": "doc1.pdf", "content": "First chunk content."},
        {"filename": "doc2.pdf", "content": "Second chunk content."},
    ]
    block = _build_context_block(chunks)

    assert "[Excerpt 1 — source: doc1.pdf]" in block
    assert "[Excerpt 2 — source: doc2.pdf]" in block
    assert "First chunk content." in block
    assert "Second chunk content." in block
    # Excerpt 1 must appear before Excerpt 2 in the string
    assert block.index("Excerpt 1") < block.index("Excerpt 2")


def test_build_context_block_empty_list():
    assert _build_context_block([]) == ""


# --- rate-limit handling -------------------------------------------------

def test_retry_after_seconds_parses_header():
    from app.services.generation.llm_client import retry_after_seconds
    assert retry_after_seconds({"retry-after": "3"}) == 3.0
    assert retry_after_seconds({"retry-after": "2.5"}) == 2.5


def test_retry_after_seconds_missing_or_garbage_is_none():
    from app.services.generation.llm_client import retry_after_seconds
    assert retry_after_seconds({}) is None
    assert retry_after_seconds({"retry-after": "soon"}) is None


def test_describe_rate_limit_uses_providers_own_message():
    import json
    from app.services.generation.llm_client import describe_rate_limit
    body = json.dumps({"error": {"message": "Rate limit reached for model X on tokens per minute (TPM): Limit 8000"}})
    msg = describe_rate_limit(body, {"retry-after": "4"})
    assert "tokens per minute (TPM): Limit 8000" in msg
    assert "Retry after ~4s" in msg
    # The old hard-coded plan limits must not come back.
    assert "14,400" not in msg


def test_describe_rate_limit_falls_back_to_raw_text():
    from app.services.generation.llm_client import describe_rate_limit
    assert "upstream said no" in describe_rate_limit("upstream said no", {})


def test_describe_rate_limit_hides_the_organisation_id():
    from app.services.generation.llm_client import describe_rate_limit
    body = '{"error": {"message": "Rate limit reached for model `m` in organization `org_abc123XYZ` on requests per day"}}'
    msg = describe_rate_limit(body, {})
    assert "org_" not in msg and "on requests per day" in msg
