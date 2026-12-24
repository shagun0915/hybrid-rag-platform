from app.api.evaluation import summarize_report
from app.core.redact import redact_contacts
from app.services.evaluation.retrieval_comparison import answer_rank, score


def test_summarize_report_counts_only_cases_that_ran_and_drops_answers():
    summary = summarize_report({
        "timestamp": "t",
        "results": [
            {"id": "a", "passed": True, "answer": "private text"},
            {"id": "b", "passed": False},
            {"id": "c", "error": "HTTP 502"},
        ],
    })
    assert (summary["total"], summary["completed"], summary["passed"]) == (3, 2, 1)
    assert "answer" not in summary["cases"][0]
    assert summary["cases"][2]["failed_to_run"] is True


def test_redact_contacts_hides_email_and_phone():
    out = redact_contacts("Reach me: jane.doe@example.com or +91 98765 43210.")
    assert "example.com" not in out and "43210" not in out


def test_redact_contacts_leaves_measurements_alone():
    text = "Rank-1 accuracy 98.49% on 6000 samples from 150 subjects, EER 0.0040."
    assert redact_contacts(text) == text


def test_answer_rank_needs_every_evidence_group():
    case = {"evidence": [["bi-encoder"], ["cross-encoder", "re-ranker"]]}
    chunks = [{"content": "a bi\u2011encoder"}, {"content": "noise"}, {"content": "a Re-Ranker"}]
    assert answer_rank(chunks, case) == 3
    assert answer_rank(chunks[:2], case) is None


def test_score_reports_found_and_mean_reciprocal_rank():
    assert score([1, 2, None, None]) == {"found": 2, "total": 4, "mrr": 0.375}
