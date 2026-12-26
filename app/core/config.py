"""
Central configuration for the app.

Why this exists (Day 1 concept):
Hard-coding a database URL or API key directly in code is a common
enterprise anti-pattern — you already know this from Checkmarx/SonarQube
findings. Pydantic's BaseSettings reads from environment variables (or a
.env file locally), validates types, and gives the rest of the app a single
typed object to import instead of scattering os.environ.get() calls
everywhere.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_name: str = "Enterprise RAG Platform"
    environment: str = "development"

    # Security / abuse control.
    # Every endpoint is unauthenticated by design (public demo), so the
    # real exposure is cost/DoS abuse of the LLM-backed and CPU-backed
    # endpoints, not data theft. Two controls:
    #  - Per-IP rate limits on the expensive endpoints (in-memory,
    #    fixed-window — fine for the single free-tier instance the
    #    deployment actually runs; see app/core/rate_limit.py).
    #  - An optional admin token gating the one destructive endpoint
    #    (DELETE /documents/{id}). Empty (the default) = no gate, so
    #    local dev and the test suite are unaffected; set it in the
    #    deployment to stop a stranger wiping the corpus. Uploads stay
    #    open (the demo needs them) and lean on the rate limit instead.
    admin_token: str = ""
    rate_limit_query_per_minute: int = 20
    rate_limit_upload_per_minute: int = 5

    # How many memory-heavy requests (questions AND uploads together) run
    # at once; see app/core/concurrency.py. A per-minute rate limit does not
    # stop ~30s requests from overlapping, and separate caps for the two
    # endpoints still let an upload and a question run side by side.
    max_concurrent_heavy_requests: int = 1

    # Database (Postgres + pgvector)
    database_url: str = (
        "postgresql+asyncpg://rag_user:rag_password@db:5432/rag_platform"
    )

    # Embeddings — dimension must match whatever embedding model is in use
    # (e.g. 384 for a small sentence-transformers model, 1536 for OpenAI
    # text-embedding-3-small). Kept configurable rather than hard-coded,
    # same as every other tunable in this class.
    embedding_dimension: int = 384

    # Retrieval defaults (also configurable, not hard-coded — Day 4+)
    retrieval_top_k: int = 10
    rerank_top_n: int = 5
    # Two limits on what reaches the LLM, both off by default (see
    # app/services/retrieval/context.py). The best excerpt is always kept.
    min_source_score: float = 0.0  # drop excerpts the reranker scores lower
    max_context_words: int = 0  # total words across excerpts; 0 = no limit
    rrf_k: int = 60  # Reciprocal Rank Fusion constant — see hybrid_search.py

    # Chunking strategy — swappable, same pattern as LLM_PROVIDER.
    # "semantic" (default) groups sentences by embedding-similarity
    # topic shifts, not fixed word counts — see semantic_chunker.py.
    # "fixed" is the original Day 2 word-count splitter, kept available
    # for comparison/rollback, and as the practical choice for CPU-limited
    # deployments — see fixed_chunk_size_words below.
    chunking_strategy: str = "semantic"
    semantic_similarity_threshold: float = 0.55
    semantic_chunk_max_words: int = 300
    semantic_chunk_min_words: int = 50
    # Sentences repeated from the previous chunk, so a point that straddles
    # a boundary stays readable. 0 = no overlap.
    semantic_chunk_overlap_sentences: int = 0

    # Fixed-strategy chunk size — tunable per environment. Larger chunks
    # mean fewer total embedding calls per document, which matters on a
    # CPU-limited host: a real deployment finding was that a large PDF's
    # many sequential embedding calls could exceed a free-tier host's
    # request timeout. Bumping this up (e.g. to 500-600 on a constrained
    # deployment) trades a little retrieval precision for meaningfully
    # fewer calls per upload. Local dev can stay at the smaller default.
    fixed_chunk_size_words: int = 220
    fixed_chunk_overlap_words: int = 40

    # Agentic retrieval (Day 5) — the iteration cap is not optional to
    # set; every agent loop needs one, or a persistently weak query would
    # retry forever. See agentic_retrieval.py.
    max_retrieval_attempts: int = 2
    min_rerank_score: float = 0.5  # sigmoid-scaled, 0-1 — see reranker.py

    # Query expansion (v2 follow-up) — the fix documented in the README's
    # Known Limitations for the corpus-imbalance problem: search with a
    # few paraphrased variants per attempt, not just the literal query,
    # so a numerically small but relevant document class isn't
    # systematically out-competed by a larger one under one fixed
    # phrasing. Proactive (every attempt), unlike Day 5's reformulation
    # (reactive, only after a failed attempt) — see query_expansion.py.
    query_expansion_enabled: bool = True
    query_expansion_variants: int = 2

    # LLM (Day 3+) — provider is swappable via LLM_PROVIDER.
    # "ollama" = free, local, runs on your machine, no API key needed.
    # "groq" = free, cloud, no local compute needed — the right choice
    #          for a public deployment where Ollama can't run (see
    #          README Deployment section).
    # "anthropic" = real Claude, requires ANTHROPIC_API_KEY + billing.
    llm_provider: str = "ollama"
    llm_max_tokens: int = 1024

    # Ollama (local, free)
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_model: str = "llama3.1:8b"

    # Groq (cloud, free — no credit card required).
    # Groq deprecated llama-3.1-8b-instant and llama-3.3-70b-versatile for
    # the free/developer tier on 2026-06-17 (enterprise committed-spend
    # contracts unaffected) — a previously-working key now gets a 404
    # "model_not_found / you do not have access" for those. Groq's own
    # recommended migration for the 70B is openai/gpt-oss-120b.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Anthropic (cloud, paid)
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"


settings = Settings()
