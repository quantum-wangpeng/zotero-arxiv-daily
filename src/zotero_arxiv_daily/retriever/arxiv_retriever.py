from .base import BaseRetriever, register_retriever
import arxiv
from arxiv import Result as ArxivResult
from ..protocol import Paper
from ..utils import extract_markdown_from_pdf, extract_tex_code_from_tar
from tempfile import TemporaryDirectory
import feedparser
from tqdm import tqdm
import multiprocessing
import os
from queue import Empty
from time import sleep
from typing import Any, Callable, TypeVar
from loguru import logger
import requests
import random
import re

T = TypeVar("T")

DOWNLOAD_TIMEOUT = (10, 60)
PDF_EXTRACT_TIMEOUT = 180
TAR_EXTRACT_TIMEOUT = 180


def _download_file(url: str, path: str) -> None:
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def _run_in_subprocess(
    result_queue: Any,
    func: Callable[..., T | None],
    args: tuple[Any, ...],
) -> None:
    try:
        result_queue.put(("ok", func(*args)))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _run_with_hard_timeout(
    func: Callable[..., T | None],
    args: tuple[Any, ...],
    *,
    timeout: float,
    operation: str,
    paper_title: str,
) -> T | None:
    start_methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in start_methods else start_methods[0])
    result_queue = context.Queue()
    process = context.Process(target=_run_in_subprocess, args=(result_queue, func, args))
    process.start()

    try:
        status, payload = result_queue.get(timeout=timeout)
    except Empty:
        if process.is_alive():
            process.kill()
        process.join(5)
        result_queue.close()
        result_queue.join_thread()
        logger.warning(f"{operation} timed out for {paper_title} after {timeout} seconds")
        return None

    process.join(5)
    result_queue.close()
    result_queue.join_thread()

    if status == "ok":
        return payload

    logger.warning(f"{operation} failed for {paper_title}: {payload}")
    return None


def _extract_text_from_pdf_worker(pdf_url: str) -> str:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.pdf")
        _download_file(pdf_url, path)
        return extract_markdown_from_pdf(path)


def _extract_text_from_html_worker(html_url: str) -> str | None:
    import trafilatura

    downloaded = trafilatura.fetch_url(html_url)
    if downloaded is None:
        raise ValueError(f"Failed to download HTML from {html_url}")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text:
        raise ValueError(f"No text extracted from {html_url}")
    return text


def _extract_text_from_tar_worker(source_url: str, paper_id: str, paper_title: str | None = None) -> str | None:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.tar.gz")
        _download_file(source_url, path)
        file_contents = extract_tex_code_from_tar(path, paper_id, paper_title=paper_title)
        if not file_contents or "all" not in file_contents:
            raise ValueError("Main tex file not found.")
        return file_contents["all"]


def _paper_from_rss(entry, paper_id: str) -> Paper:
    # The arXiv Atom feed supplies title, abstract and dc:creator.
    # Do not make further arXiv requests after a forbidden API response.
    title = " ".join(str(entry.get("title", "")).split())
    summary = str(entry.get("summary", "")).strip()
    abstract = re.sub(
        r"^\s*arXiv:\S+\s+Announce Type:\s*\S+\s+Abstract:\s*",
        "", summary, count=1, flags=re.IGNORECASE,
    ).strip()
    if not title or not abstract or not re.fullmatch(
        r"(?:\d{4}\.\d{4,5}|[A-Za-z][A-Za-z0-9.-]*/\d{7})(?:v\d+)?", paper_id
    ):
        raise ValueError(f"RSS entry lacks usable metadata: {paper_id}")
    names = [
        str(author.get("name", "")).strip()
        for author in entry.get("authors", [])
        if author.get("name")
    ]
    if not names:
        creator = entry.get("author") or entry.get("dc_creator") or ""
        names = [str(creator)] if creator else []
    # arXiv encodes comma-separated names in a single dc:creator element.
    authors = [name.strip() for value in names for name in value.split(",") if name.strip()]
    return Paper(
        source="arxiv", title=title, authors=authors, abstract=abstract,
        url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
        full_text=None,
    )


@register_retriever("arxiv")
class ArxivRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        if self.config.source.arxiv.category is None:
            raise ValueError("category must be specified for arxiv.")

    def _retrieve_raw_papers(self) -> list[ArxivResult | Paper]:
        # Retry at the batch level, not inside the library: a 403 must not
        # trigger repeated requests against an access restriction.
        client = arxiv.Client(num_retries=0, delay_seconds=10)
        query = '+'.join(self.config.source.arxiv.category)
        include_cross_list = self.config.source.arxiv.get("include_cross_list", False)
        # Retrieve RSS paper IDs and log enough metadata to diagnose empty feeds.
        rss_url = f"https://rss.arxiv.org/atom/{query}"
        feed = feedparser.parse(rss_url)
        status = getattr(feed, "status", None)
        feed_title = getattr(getattr(feed, "feed", None), "title", "")
        entries = getattr(feed, "entries", [])
        parse_error = getattr(feed, "bozo_exception", None)
        is_malformed = bool(getattr(feed, "bozo", False))

        logger.info(
            f"arXiv RSS: url={rss_url}, http_status={status if status is not None else 'unknown'}, "
            f"title={feed_title!r}, total_entries={len(entries)}, bozo={is_malformed}"
        )

        # Don't silently count HTTP errors or malformed, empty documents as
        # "no new papers": these are retrieval failures, not an empty digest.
        if status is not None and not 200 <= status < 300:
            raise RuntimeError(f"arXiv RSS returned HTTP {status}: {rss_url}")
        if is_malformed:
            logger.warning(f"arXiv RSS parse warning: {parse_error}")
            if not entries:
                raise RuntimeError(f"arXiv RSS is malformed and has no entries: {rss_url}")
        if 'Feed error for query' in feed_title:
            raise ValueError(f"Invalid ARXIV_QUERY: {query}.")
        if not feed_title and not entries:
            raise RuntimeError(f"arXiv RSS returned no feed title or entries: {rss_url}")

        raw_papers = []
        allowed_announce_types = {"new", "cross"} if include_cross_list else {"new"}
        announce_types = {}
        for entry in entries:
            announce_type = entry.get("arxiv_announce_type", "new")
            announce_types[announce_type] = announce_types.get(announce_type, 0) + 1

        entries_by_id = {
            i.get("id", "").removeprefix("oai:arXiv.org:"): i
            for i in entries
            if i.get("arxiv_announce_type", "new") in allowed_announce_types
        }
        all_paper_ids = list(entries_by_id)
        logger.info(
            f"arXiv RSS: announce_types={announce_types}, "
            f"eligible_papers={len(all_paper_ids)}, include_cross_list={include_cross_list}"
        )
        if not all_paper_ids:
            logger.warning(
                "arXiv RSS has no eligible new-paper entries; "
                "this may reflect its publication schedule or an empty feed."
            )
        if self.config.executor.debug:
            all_paper_ids = all_paper_ids[:10]

        def rss_fallback(status: int) -> list[Paper]:
            # Rebuild the whole selected set from the same feed. This avoids
            # duplicate papers and any extra arXiv requests during this run.
            logger.warning(
                f"arXiv API HTTP {status}; switching to RSS-only metadata. "
                "No further arXiv requests; full text and affiliations unavailable."
            )
            papers = []
            for paper_id in all_paper_ids:
                try:
                    papers.append(_paper_from_rss(entries_by_id[paper_id], paper_id))
                except ValueError as exc:
                    logger.warning(str(exc))
            logger.warning(f"RSS-only fallback recovered {len(papers)}/{len(all_paper_ids)} papers")
            if not papers:
                raise RuntimeError("arXiv API unavailable and RSS fallback has no usable papers")
            return papers

        # Get full information of each paper from arxiv api
        bar = tqdm(total=len(all_paper_ids))

        max_batch_retries = 3
        batch_retry_delay = 60
        retryable_statuses = {429, 500, 502, 503, 504}

        for i in range(0, len(all_paper_ids), 20):
            batch_ids = all_paper_ids[i:i + 20]
            search = arxiv.Search(id_list=batch_ids)
            fallback_to_single = False

            for attempt in range(max_batch_retries):
                try:
                    batch = list(client.results(search))
                    raw_papers.extend(batch)
                    bar.update(len(batch_ids))
                    break

                except arxiv.HTTPError as exc:
                    status = getattr(exc, "status", None)

                    if status == 403:
                        bar.close()
                        return rss_fallback(status)

                    if status == 406:
                        logger.warning(
                            f"arXiv API 406 on batch {i // 20}. "
                            "Falling back to per-paper requests."
                        )
                        fallback_to_single = True
                        break

                    if status in retryable_statuses and attempt < max_batch_retries - 1:
                        wait = min(600, batch_retry_delay * (2 ** attempt))
                        wait += random.randint(0, 30)

                        logger.warning(
                            f"arXiv API {status} on batch {i // 20}, "
                            f"retry {attempt + 1}/{max_batch_retries} in {wait}s"
                        )

                        sleep(wait)
                    elif status in retryable_statuses:
                        bar.close()
                        return rss_fallback(status)
                    else:
                        bar.close()
                        raise

            if fallback_to_single:
                recovered = 0
                for index, paper_id in enumerate(batch_ids):
                    try:
                        papers = list(client.results(arxiv.Search(id_list=[paper_id])))
                        raw_papers.extend(papers)
                        recovered += len(papers)
                    except arxiv.HTTPError as exc:
                        status = getattr(exc, "status", None)
                        if status == 403 or status in retryable_statuses:
                            bar.close()
                            return rss_fallback(status)
                        logger.warning(
                            f"Skipping arXiv paper {paper_id} due to API error status {status}"
                        )

                    if index + 1 < len(batch_ids):
                        sleep(1)

                logger.info(
                    f"Recovered {recovered}/{len(batch_ids)} papers "
                    f"from batch {i // 20} using per-paper requests"
                )
                bar.update(len(batch_ids))

            if i + 20 < len(all_paper_ids):
                sleep(3)
        bar.close()

        return raw_papers

    def convert_to_paper(self, raw_paper: ArxivResult | Paper) -> Paper:
        if isinstance(raw_paper, Paper):
            return raw_paper
        title = raw_paper.title
        authors = [a.name for a in raw_paper.authors]
        abstract = raw_paper.summary
        pdf_url = raw_paper.pdf_url
        full_text = extract_text_from_tar(raw_paper)
        if full_text is None:
            full_text = extract_text_from_html(raw_paper)
        if full_text is None:
            full_text = extract_text_from_pdf(raw_paper)
        return Paper(
            source=self.name,
            title=title,
            authors=authors,
            abstract=abstract,
            url=raw_paper.entry_id,
            pdf_url=pdf_url,
            full_text=full_text,
        )


def extract_text_from_html(paper: ArxivResult) -> str | None:
    html_url = paper.entry_id.replace("/abs/", "/html/")
    try:
        return _extract_text_from_html_worker(html_url)
    except Exception as exc:
        logger.warning(f"HTML extraction failed for {paper.title}: {exc}")
        return None


def extract_text_from_pdf(paper: ArxivResult) -> str | None:
    if paper.pdf_url is None:
        logger.warning(f"No PDF URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_pdf_worker,
        (paper.pdf_url,),
        timeout=PDF_EXTRACT_TIMEOUT,
        operation="PDF extraction",
        paper_title=paper.title,
    )


def extract_text_from_tar(paper: ArxivResult) -> str | None:
    source_url = paper.source_url()
    if source_url is None:
        logger.warning(f"No source URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_tar_worker,
        (source_url, paper.entry_id, paper.title),
        timeout=TAR_EXTRACT_TIMEOUT,
        operation="Tar extraction",
        paper_title=paper.title,
    )
