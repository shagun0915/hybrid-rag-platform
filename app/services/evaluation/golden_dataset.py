"""
Golden evaluation dataset, built on the documents in `eval_corpus/`
(AI agent and retrieval guides, PostgreSQL and pgvector documentation).

The questions were written from the source text BEFORE any of them was
run, so they are not picked to suit what the system already gets right.
(The first dataset was chosen from answers that had already passed manual
testing, which flattered the scores.)

Each answerable case:
- question: what gets sent to /query
- category: exact (a figure or term), paraphrase (worded differently from
  the source), similar_docs (several documents cover nearby ground), or
  two_passages (the answer needs two places)
- expected_source_document: filename that should appear in the sources
- also_accepted_documents: other documents that state the same answer
- evidence: the quoted passage(s) that hold the answer. A list of groups:
  every group must be found, and any one quote within a group counts.
  Used to score retrieval at passage level.
- expected_answer_keywords: substrings expected in a correct answer. A
  cheap check; some are weak on their own.
- expected_answer_summary: what a correct answer says, for the LLM judge

Unanswerable cases have `unanswerable: True`: nothing in the corpus
answers them, and the right behaviour is to say so.
"""

GOLDEN_DATASET = [
    {
        "id": "rank_weights",
        "category": "exact",
        "question": "What default weights does ts_rank use for the D, C, B and A labels?",
        "expected_source_document": "postgres-textsearch-controls.md",
        "evidence": [
            [
                "{0.1, 0.2, 0.4, 1.0}"
            ]
        ],
        "expected_answer_keywords": [
            "0.1",
            "0.4"
        ],
        "expected_answer_summary": "D 0.1, C 0.2, B 0.4, A 1.0."
    },
    {
        "id": "ef_search_default",
        "category": "exact",
        "question": "What is the default size of the candidate list for an HNSW search in pgvector?",
        "expected_source_document": "pgvector-readme.md",
        "evidence": [
            [
                "(40 by default)"
            ]
        ],
        "expected_answer_keywords": [
            "40"
        ],
        "expected_answer_summary": "40."
    },
    {
        "id": "hnsw_max_dims",
        "category": "exact",
        "question": "Up to how many dimensions can a `vector` column have to be indexed with HNSW?",
        "expected_source_document": "pgvector-readme.md",
        "evidence": [
            [
                "up to 2,000 dimensions"
            ]
        ],
        "expected_answer_keywords": [
            "2,000"
        ],
        "expected_answer_summary": "Up to 2,000 dimensions."
    },
    {
        "id": "hnsw_m_default",
        "category": "exact",
        "question": "How many connections per layer does a pgvector HNSW index allow by default?",
        "expected_source_document": "pgvector-readme.md",
        "evidence": [
            [
                "connections per layer (16 by default)"
            ]
        ],
        "expected_answer_keywords": [
            "16"
        ],
        "expected_answer_summary": "16."
    },
    {
        "id": "xid_wraparound",
        "category": "exact",
        "question": "How often must every table be vacuumed to avoid transaction ID wraparound problems?",
        "expected_source_document": "postgres-routine-vacuuming.md",
        "evidence": [
            [
                "once every two billion transactions"
            ]
        ],
        "expected_answer_keywords": [
            "billion"
        ],
        "expected_answer_summary": "At least once every two billion transactions."
    },
    {
        "id": "score_range",
        "category": "exact",
        "question": "What range does a cross-encoder's relevance score fall in?",
        "expected_source_document": "sentence-transformers-retrieve-rerank.md",
        "evidence": [
            [
                "a single score between 0 and 1"
            ]
        ],
        "expected_answer_keywords": [
            "0",
            "1"
        ],
        "expected_answer_summary": "Between 0 and 1."
    },
    {
        "id": "llama2_vocab",
        "category": "exact",
        "question": "How large is Llama 2's token vocabulary?",
        "expected_source_document": "agents-course-what-are-llms.md",
        "evidence": [
            [
                "around 32,000 tokens"
            ]
        ],
        "expected_answer_keywords": [
            "32,000"
        ],
        "expected_answer_summary": "Around 32,000 tokens."
    },
    {
        "id": "agency_router",
        "category": "exact",
        "question": "In the spectrum of agency, what is it called when an agent's output decides basic control flow?",
        "expected_source_document": "agents-course-what-are-agents.md",
        "evidence": [
            [
                "Agent output determines basic control flow"
            ]
        ],
        "expected_answer_keywords": [
            "Router"
        ],
        "expected_answer_summary": "A router."
    },
    {
        "id": "all_words_query",
        "category": "paraphrase",
        "question": "Which function turns plain text into a search that insists on every remaining word being present?",
        "expected_source_document": "postgres-textsearch-controls.md",
        "evidence": [
            [
                "(AND) tsquery operator is inserted between surviving words"
            ]
        ],
        "expected_answer_keywords": [
            "plainto_tsquery"
        ],
        "expected_answer_summary": "plainto_tsquery, which joins the words with AND."
    },
    {
        "id": "stop_words",
        "category": "paraphrase",
        "question": "Why are words like 'the' and 'of' thrown away before indexing?",
        "expected_source_document": "postgres-textsearch-intro.md",
        "evidence": [
            [
                "so common that they are useless for searching"
            ]
        ],
        "expected_answer_keywords": [
            "common"
        ],
        "expected_answer_summary": "They are stop words, too common to be useful."
    },
    {
        "id": "lossy_index",
        "category": "paraphrase",
        "question": "Which kind of text index can report rows that do not really match, so each one must be double-checked?",
        "expected_source_document": "postgres-textsearch-indexes.md",
        "evidence": [
            [
                "A GiST index is lossy"
            ]
        ],
        "expected_answer_keywords": [
            "GiST"
        ],
        "expected_answer_summary": "A GiST index, because it is lossy."
    },
    {
        "id": "made_up_weather",
        "category": "paraphrase",
        "question": "Why might an AI model invent today's forecast when it has no way to look things up?",
        "expected_source_document": "agents-course-tools.md",
        "evidence": [
            [
                "will potentially hallucinate random weather"
            ]
        ],
        "expected_answer_keywords": [
            "training"
        ],
        "expected_answer_summary": "Its knowledge stops at its training data, so it hallucinates."
    },
    {
        "id": "model_runs_code",
        "category": "paraphrase",
        "question": "Can a language model run a function all by itself?",
        "expected_source_document": "agents-course-tools.md",
        "also_accepted_documents": ["agents-course-what-are-agents.md"],
        "evidence": [
            [
                "no way to call tools on their own"
            ]
        ],
        "expected_answer_keywords": [
            "text"
        ],
        "expected_answer_summary": "No. It only generates text; the agent executes the call."
    },
    {
        "id": "cheaper_vector_index",
        "category": "paraphrase",
        "question": "Which vector index is quicker to build and lighter on memory, but weaker at query time?",
        "expected_source_document": "pgvector-readme.md",
        "evidence": [
            [
                "faster build times and uses less memory than HNSW"
            ]
        ],
        "expected_answer_keywords": [
            "IVFFlat"
        ],
        "expected_answer_summary": "IVFFlat."
    },
    {
        "id": "short_question_long_passage",
        "category": "paraphrase",
        "question": "My searches are a few words but the answers are long passages. What kind of semantic search is that?",
        "expected_source_document": "sentence-transformers-semantic-search.md",
        "evidence": [
            [
                "asymmetric semantic search"
            ]
        ],
        "expected_answer_keywords": [
            "asymmetric"
        ],
        "expected_answer_summary": "Asymmetric semantic search."
    },
    {
        "id": "why_not_score_everything",
        "category": "paraphrase",
        "question": "Why not judge every document in the collection with the most accurate model?",
        "expected_source_document": "sentence-transformers-retrieve-rerank.md",
        "evidence": [
            [
                "would be rather slow"
            ]
        ],
        "expected_answer_keywords": [
            "slow"
        ],
        "expected_answer_summary": "A cross-encoder over thousands or millions of pairs is too slow."
    },
    {
        "id": "after_the_action",
        "category": "paraphrase",
        "question": "Once a digital butler gets the result of something it did, where does that result go?",
        "expected_source_document": "agents-course-thought-action-observation.md",
        "evidence": [
            [
                "added to the prompt as additional context"
            ]
        ],
        "expected_answer_keywords": [
            "context"
        ],
        "expected_answer_summary": "It is added to the prompt as context for the next step."
    },
    {
        "id": "blocking_cleanup",
        "category": "paraphrase",
        "question": "Which cleanup command wins back the most disk space but runs far slower?",
        "expected_source_document": "postgres-routine-vacuuming.md",
        "evidence": [
            [
                "can reclaim more disk space but runs much more slowly"
            ]
        ],
        "expected_answer_keywords": [
            "VACUUM FULL"
        ],
        "expected_answer_summary": "VACUUM FULL."
    },
    {
        "id": "approximate_index",
        "category": "similar_docs",
        "question": "What changes about query results after adding one of pgvector's approximate indexes?",
        "expected_source_document": "pgvector-readme.md",
        "evidence": [
            [
                "you will see different results for queries after adding an approximate index"
            ]
        ],
        "expected_answer_keywords": [
            "different"
        ],
        "expected_answer_summary": "Results can differ, trading some recall for speed."
    },
    {
        "id": "literal_match_weakness",
        "category": "similar_docs",
        "question": "What does matching literal words miss that searching by meaning catches?",
        "expected_source_document": "sentence-transformers-retrieve-rerank.md",
        "also_accepted_documents": ["sentence-transformers-semantic-search.md"],
        "evidence": [
            [
                "will not recognize synonyms, acronyms or spelling variations",
                "perform well given synonyms, abbreviations, and misspellings"
            ]
        ],
        "expected_answer_keywords": [
            "synonym"
        ],
        "expected_answer_summary": "Synonyms, acronyms or abbreviations, and spelling variations."
    },
    {
        "id": "preferred_text_index",
        "category": "similar_docs",
        "question": "Which index type does PostgreSQL prefer for full-text search?",
        "expected_source_document": "postgres-textsearch-indexes.md",
        "evidence": [
            [
                "GIN indexes are the preferred text search index type"
            ]
        ],
        "expected_answer_keywords": [
            "GIN"
        ],
        "expected_answer_summary": "GIN."
    },
    {
        "id": "faster_gin_build",
        "category": "similar_docs",
        "question": "Which setting would you raise to make building a GIN text index faster?",
        "expected_source_document": "postgres-textsearch-indexes.md",
        "evidence": [
            [
                "GIN index build time can often be improved by increasing maintenance_work_mem"
            ]
        ],
        "expected_answer_keywords": [
            "maintenance_work_mem"
        ],
        "expected_answer_summary": "maintenance_work_mem."
    },
    {
        "id": "closeness_ranking",
        "category": "similar_docs",
        "question": "Which ranking function rewards query words that appear close together?",
        "expected_source_document": "postgres-textsearch-controls.md",
        "evidence": [
            [
                "computes the cover density ranking"
            ]
        ],
        "expected_answer_keywords": [
            "ts_rank_cd"
        ],
        "expected_answer_summary": "ts_rank_cd (cover density ranking)."
    },
    {
        "id": "two_stage_search",
        "category": "two_passages",
        "question": "What are the two stages of retrieve and re-rank, and which kind of model does each use?",
        "expected_source_document": "sentence-transformers-retrieve-rerank.md",
        "evidence": [
            [
                "we can use a bi-encoder"
            ],
            [
                "re-ranker based on a Cross-Encoder"
            ]
        ],
        "expected_answer_keywords": [
            "bi-encoder",
            "cross-encoder"
        ],
        "expected_answer_summary": "A bi-encoder (or lexical search) retrieves candidates; a cross-encoder re-ranks them."
    },
    {
        "id": "agent_loop",
        "category": "two_passages",
        "question": "What three steps does an agent repeat, and what programming construct is that compared to?",
        "expected_source_document": "agents-course-thought-action-observation.md",
        "evidence": [
            [
                "observing (Observe)"
            ],
            [
                "while loop"
            ]
        ],
        "expected_answer_keywords": [
            "Observ",
            "while"
        ],
        "expected_answer_summary": "Thought, action, observation, like a while loop."
    },
    {
        "id": "agent_two_parts",
        "category": "two_passages",
        "question": "What are the two main parts of an agent and what does each do?",
        "expected_source_document": "agents-course-what-are-agents.md",
        "evidence": [
            [
                "The Brain (AI Model)"
            ],
            [
                "The Body (Capabilities and Tools)"
            ]
        ],
        "expected_answer_keywords": [
            "Brain",
            "Body"
        ],
        "expected_answer_summary": "The brain (model) reasons and plans; the body (tools) is what it can do."
    },
    {
        "id": "capital_of_france",
        "category": "unanswerable",
        "question": "What is the capital of France?",
        "unanswerable": True
    },
    {
        "id": "llama3_attention_heads",
        "category": "unanswerable",
        "question": "How many attention heads does Llama 3 have?",
        "unanswerable": True
    },
    {
        "id": "pgvector_first_release",
        "category": "unanswerable",
        "question": "In what year was pgvector first released?",
        "unanswerable": True
    },
    {
        "id": "work_mem_default",
        "category": "unanswerable",
        "question": "What is the default value of PostgreSQL's work_mem setting?",
        "unanswerable": True
    }
]
