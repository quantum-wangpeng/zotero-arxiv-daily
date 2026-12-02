"""Tests for ArxivRetriever."""

import time
from types import SimpleNamespace

import feedparser

from zotero_arxiv_daily.retriever.arxiv_retriever import ArxivRetriever, _run_with_hard_timeout
import zotero_arxiv_daily.retriever.arxiv_retriever as arxiv_retriever


def _sleep_and_return(value: str, delay_seconds: float) -> str:
    time.sleep(delay_seconds)
    return value


def _raise_runtime_error() -> None:
    raise RuntimeError("boom")


def test_arxiv_retriever(config, mock_feedparser, monkeypatch):
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    # The RSS fixture gives us paper IDs.  After feedparser, the code calls
    # arxiv.Client().results(search) which makes real HTTP requests.  We mock
    # the arxiv Client so the test stays offline.
    new_entries = [
        e for e in mock_feedparser.entries
        if e.get("arxiv_announce_type", "new") == "new"
    ]
    paper_ids = [e.id.removeprefix("oai:arXiv.org:") for e in new_entries]

    # Build fake ArxivResult-like objects matching each RSS entry
    fake_results = []
    for entry in new_entries:
        pid = entry.id.removeprefix("oai:arXiv.org:")
        fake_results.append(SimpleNamespace(
            title=entry.title,
            authors=[SimpleNamespace(name="Test Author")],
            summary="Test abstract",
            pdf_url=f"https://arxiv.org/pdf/{pid}",
            entry_id=f"https://arxiv.org/abs/{pid}",
            source_url=lambda pid=pid: f"https://arxiv.org/e-print/{pid}",
        ))

    class FakeClient:
        def __init__(self, **kw):
            pass
        def results(self, search):
            return iter(fake_results)

    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", FakeClient)

    # Skip file downloads in convert_to_paper
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_html", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_pdf", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_tar", lambda paper: None)

    retriever = ArxivRetriever(config)
    papers = retriever.retrieve_papers()

    assert len(papers) == len(new_entries)
    assert set(p.title for p in papers) == set(e.title for e in new_entries)


def test_run_with_hard_timeout_returns_value():
    result = _run_with_hard_timeout(
        _sleep_and_return, ("done", 0.01), timeout=1, operation="test op", paper_title="paper"
    )
    assert result == "done"


def test_run_with_hard_timeout_returns_none_on_timeout(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(arxiv_retriever, "logger", SimpleNamespace(warning=warnings.append))
    result = _run_with_hard_timeout(
        _sleep_and_return, ("done", 1.0), timeout=0.01, operation="test op", paper_title="paper"
    )
    assert result is None
    assert "timed out" in warnings[0]


def test_run_with_hard_timeout_returns_none_on_failure(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(arxiv_retriever, "logger", SimpleNamespace(warning=warnings.append))
    result = _run_with_hard_timeout(
        _raise_runtime_error, (), timeout=1, operation="test op", paper_title="paper"
    )
    assert result is None
    assert "boom" in warnings[0]



def test_arxiv_retriever_falls_back_to_per_paper_on_batch_406(
    config, mock_feedparser, monkeypatch
):
    monkeypatch.setattr(arxiv_retriever, "sleep", lambda _: None)

    new_entries = [
        e for e in mock_feedparser.entries
        if e.get("arxiv_announce_type", "new") == "new"
    ]
    fake_results_by_id = {}
    for entry in new_entries:
        pid = entry.id.removeprefix("oai:arXiv.org:")
        fake_results_by_id[pid] = SimpleNamespace(
            title=entry.title,
            authors=[SimpleNamespace(name="Test Author")],
            summary="Test abstract",
            pdf_url=f"https://arxiv.org/pdf/{pid}",
            entry_id=f"https://arxiv.org/abs/{pid}",
            source_url=lambda pid=pid: f"https://arxiv.org/e-print/{pid}",
        )

    warnings: list[str] = []

    class FakeClient:
        def __init__(self, **kw):
            pass

        def results(self, search):
            ids = list(search.id_list)
            if len(ids) > 1:
                raise arxiv_retriever.arxiv.HTTPError(
                    "https://export.arxiv.org/api/query", 0, 406
                )
            return iter([fake_results_by_id[ids[0]]])

    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", FakeClient)
    monkeypatch.setattr(
        arxiv_retriever,
        "logger",
        SimpleNamespace(warning=warnings.append, info=lambda _: None),
    )
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_html", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_pdf", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_tar", lambda paper: None)

    retriever = ArxivRetriever(config)
    papers = retriever.retrieve_papers()

    assert len(papers) == len(new_entries)
    assert any("Falling back to per-paper requests" in warning for warning in warnings)


def test_arxiv_retriever_skips_single_paper_that_still_returns_406(
    config, mock_feedparser, monkeypatch
):
    monkeypatch.setattr(arxiv_retriever, "sleep", lambda _: None)

    new_entries = [
        e for e in mock_feedparser.entries
        if e.get("arxiv_announce_type", "new") == "new"
    ]
    fake_results_by_id = {}
    for entry in new_entries:
        pid = entry.id.removeprefix("oai:arXiv.org:")
        fake_results_by_id[pid] = SimpleNamespace(
            title=entry.title,
            authors=[SimpleNamespace(name="Test Author")],
            summary="Test abstract",
            pdf_url=f"https://arxiv.org/pdf/{pid}",
            entry_id=f"https://arxiv.org/abs/{pid}",
            source_url=lambda pid=pid: f"https://arxiv.org/e-print/{pid}",
        )

    skipped_id = next(iter(fake_results_by_id))
    warnings: list[str] = []

    class FakeClient:
        def __init__(self, **kw):
            pass

        def results(self, search):
            ids = list(search.id_list)
            if len(ids) > 1:
                raise arxiv_retriever.arxiv.HTTPError(
                    "https://export.arxiv.org/api/query", 0, 406
                )
            if ids[0] == skipped_id:
                raise arxiv_retriever.arxiv.HTTPError(
                    "https://export.arxiv.org/api/query", 0, 406
                )
            return iter([fake_results_by_id[ids[0]]])

    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", FakeClient)
    monkeypatch.setattr(
        arxiv_retriever,
        "logger",
        SimpleNamespace(warning=warnings.append, info=lambda _: None),
    )
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_html", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_pdf", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_tar", lambda paper: None)

    retriever = ArxivRetriever(config)
    papers = retriever.retrieve_papers()

    assert len(papers) == len(new_entries) - 1
    assert skipped_id not in {
        paper.url.removeprefix("https://arxiv.org/abs/")
        for paper in papers
    }
    assert any(
        f"Skipping arXiv paper {skipped_id}" in warning
        for warning in warnings
    )


def test_arxiv_rss_logs_entries_and_announcement_types(config, monkeypatch):
    # The feed loaded successfully, but the user's configuration excludes cross-lists.
    # This should be distinguishable from a failed RSS request.
    feed = SimpleNamespace(
        status=200,
        bozo=False,
        feed=SimpleNamespace(title="arXiv quant-ph"),
        entries=[
            {"id": "oai:arXiv.org:2610.00001v1", "arxiv_announce_type": "cross"},
            {"id": "oai:arXiv.org:2610.00002v1", "arxiv_announce_type": "replace"},
        ],
    )
    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", lambda _: feed)
    info_messages: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(
        arxiv_retriever,
        "logger",
        SimpleNamespace(info=info_messages.append, warning=warnings.append),
    )

    papers = ArxivRetriever(config)._retrieve_raw_papers()

    assert papers == []
    assert any("http_status=200" in msg and "total_entries=2" in msg for msg in info_messages)
    assert any("eligible_papers=0" in msg for msg in info_messages)
    assert any("'cross': 1" in msg and "'replace': 1" in msg for msg in info_messages)
    assert any("no eligible new-paper entries" in msg for msg in warnings)


def test_arxiv_rss_http_error_is_not_treated_as_no_papers(config, monkeypatch):
    import pytest

    feed = SimpleNamespace(
        status=503,
        bozo=False,
        feed=SimpleNamespace(title=""),
        entries=[],
    )
    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", lambda _: feed)
    with pytest.raises(RuntimeError, match="arXiv RSS returned HTTP 503"):
        ArxivRetriever(config)._retrieve_raw_papers()


def test_arxiv_rss_empty_invalid_document_is_not_treated_as_no_papers(
    config, monkeypatch
):
    import pytest

    feed = SimpleNamespace(
        status=200,
        bozo=False,
        feed=SimpleNamespace(title=""),
        entries=[],
    )
    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", lambda _: feed)
    with pytest.raises(RuntimeError, match="no feed title or entries"):
        ArxivRetriever(config)._retrieve_raw_papers()


def test_arxiv_403_uses_rss_metadata_without_further_requests(
    config, mock_feedparser, monkeypatch
):
    calls = []
    class ForbiddenClient:
        def __init__(self, **kwargs):
            assert kwargs["num_retries"] == 0
        def results(self, search):
            calls.append(list(search.id_list))
            raise arxiv_retriever.arxiv.HTTPError(
                "https://export.arxiv.org/api/query", 0, 403
            )

    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", ForbiddenClient)
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)
    def unexpected_download(*args):
        raise AssertionError("RSS fallback must not download full text")
    for method in ("extract_text_from_tar", "extract_text_from_html", "extract_text_from_pdf"):
        monkeypatch.setattr(arxiv_retriever, method, unexpected_download)
    retriever = ArxivRetriever(config)
    raw = retriever._retrieve_raw_papers()
    expected = [e for e in mock_feedparser.entries if e.get("arxiv_announce_type") == "new"]
    assert len(raw) == len(expected)
    assert len(calls) == 1
    for paper, entry in zip(raw, expected):
        assert retriever.convert_to_paper(paper) is paper
        assert paper.title == entry.title
        assert paper.abstract
        assert not paper.abstract.startswith("arXiv:")
        assert paper.authors
        assert paper.url.startswith("https://arxiv.org/abs/")
        assert paper.pdf_url.startswith("https://arxiv.org/pdf/")
        assert paper.full_text is None


def test_arxiv_403_after_406_stops_single_requests(config, mock_feedparser, monkeypatch):
    calls = []
    class Client:
        def __init__(self, **kwargs):
            pass
        def results(self, search):
            calls.append(list(search.id_list))
            status = 406 if len(calls) == 1 else 403
            raise arxiv_retriever.arxiv.HTTPError(
                "https://export.arxiv.org/api/query", 0, status
            )
    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", Client)
    raw = ArxivRetriever(config)._retrieve_raw_papers()
    assert len(calls) == 2
    assert len(raw) == sum(e.get("arxiv_announce_type") == "new" for e in mock_feedparser.entries)
    assert all(p.full_text is None for p in raw)


def test_arxiv_transient_errors_use_bounded_retries(config, mock_feedparser, monkeypatch):
    calls = []
    waits = []
    class Client:
        def __init__(self, **kwargs):
            pass
        def results(self, search):
            calls.append(list(search.id_list))
            raise arxiv_retriever.arxiv.HTTPError(
                "https://export.arxiv.org/api/query", 0, 429
            )
    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", Client)
    monkeypatch.setattr(arxiv_retriever, "sleep", waits.append)
    monkeypatch.setattr(arxiv_retriever.random, "randint", lambda a, b: 0)
    raw = ArxivRetriever(config)._retrieve_raw_papers()
    assert len(calls) == 3
    assert waits == [60, 120]
    assert len(raw) == sum(e.get("arxiv_announce_type") == "new" for e in mock_feedparser.entries)


def test_arxiv_rss_fallback_rejects_missing_metadata(config, monkeypatch):
    import pytest
    feed = SimpleNamespace(
        status=200, bozo=False, feed=SimpleNamespace(title="arXiv quant-ph"),
        entries=[{"id": "oai:arXiv.org:2610.00001v1", "arxiv_announce_type": "new",
                  "title": "Missing abstract"}],
    )
    class Client:
        def __init__(self, **kwargs):
            pass
        def results(self, search):
            raise arxiv_retriever.arxiv.HTTPError(
                "https://export.arxiv.org/api/query", 0, 403
            )
    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", lambda _: feed)
    monkeypatch.setattr(arxiv_retriever.arxiv, "Client", Client)
    with pytest.raises(RuntimeError, match="RSS fallback has no usable papers"):
        ArxivRetriever(config)._retrieve_raw_papers()
