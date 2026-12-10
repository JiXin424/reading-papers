#!/usr/bin/env python3
"""Download a paper PDF into the workspace and print its metadata as JSON.

    python3 get_paper.py <arxiv-url|arxiv-id|doi|url|title> [--out papers] [--name SLUG] [--timeout 540]

ok=true  -> "pdf_path" (relative to the working directory) is a complete PDF.
ok=false -> "reason" explains why nothing could be downloaded; "tried" lists every attempt.
"""
import argparse
import difflib
import html as html_mod
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from paper_common import NETWORK_ERRORS, asset_links, fetch, host_of, http_open

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_ID = r"(?:\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)"
ARXIV_ID_RE = re.compile(ARXIV_ID, re.I)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
CHUNK = 65536
MIN_SPLIT = 128 * 1024
MIN_RATE = 40_000  # bytes per second that parallel ranges can be expected to sustain on this link
SLUG_MAX = 48


class DownloadError(Exception):
    """The file could not be completed."""


class RangeUnsupported(DownloadError):
    """The server answered a byte-range request with something other than that range."""


class TooLarge(DownloadError):
    """The file is too big to be fetched in the time that is left (judged from MIN_RATE)."""


class NotPdf(DownloadError):
    def __init__(self, url, body):
        super().__init__(f"{url} did not return a PDF")
        self.url = url
        self.html = body.decode("utf-8", "replace")


# ---------------------------------------------------------------- download


def is_pdf(path):
    try:
        with open(path, "rb") as f:
            return b"%PDF-" in f.read(1024)
    except OSError:
        return False


def _content_range_start(value):
    m = re.match(r"bytes (\d+)-", value or "")
    return int(m.group(1)) if m else None


def _check_deadline(deadline, url):
    if deadline and time.time() > deadline:
        raise DownloadError(f"time budget exhausted while downloading {url}")


def _pause(backoff, attempt):
    if backoff:
        time.sleep(min(backoff ** attempt, 10))


def probe(url, timeout):
    """Return (size, supports_byte_ranges) from a HEAD request; (0, False) when HEAD is refused."""
    try:
        with http_open(url, timeout=timeout, method="HEAD") as r:
            size = int(r.headers.get("Content-Length") or 0)
            return size, r.headers.get("Accept-Ranges", "").lower() == "bytes"
    except (*NETWORK_ERRORS, ValueError):
        return 0, False


def fetch_stream(url, part, attempts, timeout, backoff, deadline, size=0, ranged=False):
    """Single-connection download, resuming from the bytes already in `part` when ranges work."""
    last = None
    for attempt in range(1, attempts + 1):
        _check_deadline(deadline, url)
        done = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={done}-"} if ranged and size and 0 < done < size else {}
        try:
            with http_open(url, headers, timeout) as r:
                if headers and (r.status != 206 or _content_range_start(r.headers.get("Content-Range")) != done):
                    raise RangeUnsupported(f"{url} did not resume at byte {done}")
                with open(part, "ab" if headers else "wb") as f:
                    shutil.copyfileobj(r, f, CHUNK)
            if not size or part.stat().st_size >= size:
                return
            last = f"stopped at {part.stat().st_size} of {size} bytes"
        except NETWORK_ERRORS as e:
            last = repr(e)
        _pause(backoff, attempt)
    raise DownloadError(f"{url}: {last}")


def _fetch_range(fd, url, index, start, end, done, attempts, timeout, backoff, deadline):
    """Fetch bytes start..end of `url`, reconnecting from the last byte received after a drop."""
    pos, last = start, None
    for attempt in range(1, attempts + 1):
        _check_deadline(deadline, url)
        try:
            with http_open(url, {"Range": f"bytes={pos}-{end}"}, timeout) as r:
                got = _content_range_start(r.headers.get("Content-Range"))
                if r.status != 206 or got is None or got > end:
                    raise RangeUnsupported(f"{url} ignored the byte range {pos}-{end}")
                pos = got  # a server may send more than asked for; the bytes land at the same offsets
                while pos <= end:
                    chunk = r.read(min(CHUNK, end - pos + 1))  # never write past this range
                    if not chunk:
                        break
                    os.pwrite(fd, chunk, pos)
                    pos += len(chunk)
                    done[index] = pos - start
            if pos >= end + 1:
                return
            last = f"bytes {start}-{end} stopped at byte {pos - start} of {end - start + 1}"
        except RangeUnsupported:
            raise
        except NETWORK_ERRORS as e:
            last = f"bytes {start}-{end}: {e!r}"
        _pause(backoff, attempt)
    raise DownloadError(f"{url}: {last}")


def _fetch_chunks(fd, url, bounds, done, indexes, attempts, timeout, backoff, deadline):
    """Pull work units from the shared `indexes` iterator until they are exhausted."""
    errors = []
    while (index := next(indexes, None)) is not None:
        start, end = bounds[index]
        try:
            _fetch_range(fd, url, index, start, end, done, attempts, timeout, backoff, deadline)
        except RangeUnsupported:
            raise
        except DownloadError as e:
            errors.append(str(e))
    if errors:
        raise DownloadError("; ".join(errors))


def _report(done, size, clock):
    """Print a progress line to stderr at most every five seconds."""
    now, received = time.time(), sum(done)
    if now - clock[0] >= 5:
        rate = (received - clock[1]) / (now - clock[0]) / 1024
        sys.stderr.write(f"\r  downloading: {received * 100 // size:3d}%  {rate:6.0f} KB/s   ")
        sys.stderr.flush()
        clock[0], clock[1] = now, received


def fetch_ranges(url, part, size, connections, attempts, timeout, backoff, deadline):
    """Download `size` bytes into a preallocated file; workers share a queue of byte ranges.

    There are twice as many ranges as workers, so one stalled connection only holds up the
    small range it is on while the other workers carry on.
    """
    count = max(1, min(connections, size // MIN_SPLIT))
    unit = max(MIN_SPLIT, size // (count * 2))
    bounds = [(start, min(start + unit, size) - 1) for start in range(0, size, unit)]
    done, indexes = [0] * len(bounds), iter(range(len(bounds)))
    fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    try:
        os.ftruncate(fd, size)
        with ThreadPoolExecutor(count) as pool:
            futures = [
                pool.submit(_fetch_chunks, fd, url, bounds, done, indexes,
                            attempts, timeout, backoff, deadline)
                for _ in range(count)
            ]
            pending, clock = set(futures), [time.time(), 0]
            while pending:
                _, pending = wait(pending, timeout=5)
                _report(done, size, clock)
        errors = []
        for future in futures:
            try:
                future.result()
            except RangeUnsupported:
                raise
            except DownloadError as e:
                errors.append(str(e))
        if errors:
            raise DownloadError("; ".join(errors))
    finally:
        os.close(fd)


def download(url, dest, connections=8, attempts=6, timeout=30, backoff=1.5, deadline=None):
    """Fetch `url` into `dest`, splitting into parallel ranges when the server allows it.

    A dropped connection is resumed from the last byte received. Raises NotPdf when the
    server answers with a web page instead of a PDF and DownloadError when the file never
    completes. Returns an info dict; "skipped" is set when `dest` already holds a PDF.
    """
    dest = Path(dest)
    if dest.is_file() and is_pdf(dest):
        return {"skipped": True, "bytes": dest.stat().st_size, "connections": 0, "seconds": 0.0}
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    size, ranged = probe(url, timeout)
    started = time.time()
    # A large paper cannot finish within the budget: say so now rather than after the budget runs out.
    if size and deadline and (left := deadline - time.time()) < size / MIN_RATE:
        raise TooLarge(f"{url} is {size / 1e6:.1f} MB, which takes about {size / MIN_RATE / 60:.0f} min "
                       f"at {MIN_RATE // 1000} KB/s, but only {left / 60:.1f} min remain in the time budget")
    try:
        if size >= MIN_SPLIT and ranged:
            try:
                fetch_ranges(url, part, size, connections, attempts, timeout, backoff, deadline)
            except RangeUnsupported:
                fetch_stream(url, part, attempts, timeout, backoff, deadline)
            used = max(1, min(connections, size // MIN_SPLIT))
        else:
            fetch_stream(url, part, attempts, timeout, backoff, deadline, size, ranged)
            used = 1
        if not is_pdf(part):
            raise NotPdf(url, part.read_bytes()[: 2 << 20])
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {"bytes": dest.stat().st_size, "connections": used, "seconds": round(time.time() - started, 1)}


# ---------------------------------------------------------------- identify the paper


def parse_input(text):
    """Classify user input as ("arxiv", id) | ("doi", doi) | ("url", url) | ("title", title)."""
    text = text.strip()
    bare = re.fullmatch(rf"(?:arxiv:\s*)?({ARXIV_ID})", text, re.I)
    on_arxiv_host = re.search(r"(?:arxiv\.org|alphaxiv\.org)/(?:abs|pdf|html)/|huggingface\.co/papers/",
                              text, re.I)
    if bare or on_arxiv_host:
        m = ARXIV_ID_RE.search(text)
        if m:
            return "arxiv", m.group(0)
    doi = DOI_RE.search(text)
    if doi:
        return "doi", doi.group(1).rstrip(".,;)")
    if re.match(r"https?://", text, re.I):
        return "url", text
    return "title", text


def _attrs(tag_body):
    pairs = re.findall(r"([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*(?:=\s*(\"[^\"]*\"|'[^']*'|[^\s\"'>]+))?", tag_body)
    return {k.lower(): (v[1:-1] if v[:1] in "\"'" else v) for k, v in pairs if k}


def meta_content(html, name):
    """Value of <meta name=...> / <meta property=...> in an HTML page, or None."""
    for m in re.finditer(r"<meta\s+([^<>]*?)\s*/?>", html, re.I):
        attrs = _attrs(m.group(1))
        key = attrs.get("name") or attrs.get("property")
        if key and key.lower() == name.lower() and "content" in attrs:
            return html_mod.unescape(attrs["content"]).strip()
    return None


INTERSTITIAL_TITLE = re.compile(
    r"verifying your browser|just a moment|attention required|access denied|verify (?:that )?you are|"
    r"are you a human|enable javascript and cookies|pardon our interruption|security check|request blocked",
    re.I,
)


def page_title(html):
    """The page's <title>; "" for a browser-check or block page, which says nothing about the paper."""
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    if not m:
        return ""
    title = re.sub(r"\s+", " ", html_mod.unescape(m.group(1))).strip()
    return "" if INTERSTITIAL_TITLE.search(title) else title


def _squash(blob, tag):
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", blob, re.S)
    return re.sub(r"\s+", " ", html_mod.unescape(m.group(1))).strip() if m else ""


def parse_arxiv_atom(xml):
    """Entries of an arXiv API Atom feed as plain dicts (one dict per <entry>)."""
    entries = []
    for blob in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
        m = re.search(r"<id>\s*https?://arxiv\.org/abs/([^<]+?)\s*</id>", blob)
        if not m:
            continue
        full, version = re.match(r"^(.*?)((?:v\d+))?$", m.group(1)).groups()
        comment, summary = _squash(blob, "arxiv:comment"), _squash(blob, "summary")
        published = _squash(blob, "published")
        entries.append({
            "arxiv_id": full,
            "arxiv_id_full": m.group(1),
            "version": version,
            "title": _squash(blob, "title"),
            "summary": summary,
            "authors": [html_mod.unescape(a.strip())
                        for a in re.findall(r"<name>\s*(.*?)\s*</name>", blob, re.S)],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "comment": comment,
            "journal_ref": _squash(blob, "arxiv:journal_ref"),
            "doi": _squash(blob, "arxiv:doi"),
            "code_links": asset_links(f"{comment} {summary}"),
        })
    return entries


def arxiv_meta(arxiv_ref):
    """Metadata of one arXiv id (version optional); {} when the API cannot be reached."""
    status, body, _ = fetch(f"{ARXIV_API}?id_list={urllib.parse.quote(arxiv_ref)}&max_results=1", timeout=40)
    entries = parse_arxiv_atom(body.decode("utf-8", "replace")) if status == 200 else []
    return entries[0] if entries else {}


def arxiv_search(title):
    query = urllib.parse.quote('ti:"' + title.replace('"', " ") + '"')
    status, body, _ = fetch(f"{ARXIV_API}?search_query={query}&max_results=5", timeout=40)
    return parse_arxiv_atom(body.decode("utf-8", "replace")) if status == 200 else []


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _title_score(want, have):
    want, have = _norm(want), _norm(have)
    if not want or not have:
        return 0.0
    return 1.0 if want in have or have in want else difflib.SequenceMatcher(None, want, have).ratio()


def best_title_match(title, candidates, cutoff=0.8):
    """arXiv id of the candidate whose title matches best, or None when none is close enough."""
    scored = sorted(((_title_score(title, c.get("title")), c.get("arxiv_id")) for c in candidates),
                    key=lambda pair: pair[0], reverse=True)
    return scored[0][1] if scored and scored[0][0] >= cutoff else None


def arxiv_id_of_doi(doi):
    m = re.fullmatch(r"10\.48550/arxiv\.(.+)", doi or "", re.I)
    return m.group(1) if m else None


def arxiv_pdf_urls(arxiv_ref):
    return [f"https://arxiv.org/pdf/{arxiv_ref}", f"https://export.arxiv.org/pdf/{arxiv_ref}"]


def pdf_urls_for_doi(doi):
    """PDF URLs that follow from the DOI alone (ACL Anthology)."""
    m = re.fullmatch(r"10\.18653/v1/(.+)", doi or "", re.I)
    return [f"https://aclanthology.org/{m.group(1)}.pdf"] if m else []


def pdf_urls_for_url(url):
    """PDF URLs that follow from the page URL alone (direct .pdf, ACL Anthology, OpenReview)."""
    path = urllib.parse.urlsplit(url).path.rstrip("/")
    if path.lower().endswith(".pdf"):
        return [url]
    paper_id = path.rsplit("/", 1)[-1]
    if host_of(url) == "aclanthology.org" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-]*\d[A-Za-z0-9.\-]*", paper_id):
        return [f"https://aclanthology.org/{paper_id}.pdf"]
    m = re.search(r"[?&]id=([^&#]+)", url)
    if host_of(url) == "openreview.net" and m:
        return [f"https://openreview.net/pdf?id={m.group(1)}"]
    return []


def slugify(text):
    """Filesystem-friendly folder name: lowercase words joined by hyphens, cut at a word boundary."""
    slug = "-".join(re.findall(r"[a-z0-9]+", (text or "").lower()))
    if len(slug) > SLUG_MAX:
        slug = slug[:SLUG_MAX].rsplit("-", 1)[0]
    return slug or "paper"


# ---------------------------------------------------------------- find a downloadable copy


# What a failure on these sites means for the user, beyond the errors themselves.
BLOCK_HINTS = (
    ("openreview.net", "OpenReview requires a browser check, so the PDF cannot be downloaded here. "
                       "Ask for the PDF file or for the paper's arXiv link, if it has one."),
)


def _unregistered(doi):
    """True when the DOI registry has no handle for `doi` (its responseCode 100, "Handle Not Found")."""
    status, body, _ = fetch(f"https://doi.org/api/handles/{urllib.parse.quote(doi, safe='/')}", timeout=20)
    try:
        return json.loads(body).get("responseCode") == 100
    except (ValueError, AttributeError):
        return False


def _hint(tried, doi=None):
    if doi and _unregistered(doi):
        return ('This DOI is not registered (the DOI registry answers "Handle Not Found"), '
                "so the link is probably mistyped or incomplete.")
    hosts = {host_of(item.get("url", "")) for item in tried}
    return next((hint for host, hint in BLOCK_HINTS if host in hosts), None)


def page_pdfs(page, meta):
    """Record what a landing page says about the paper and return the PDF URL it advertises."""
    for key, field in (("citation_title", "title"), ("citation_doi", "doi"), ("citation_date", "date")):
        value = meta_content(page, key)
        if value and not meta.get(field):
            meta[field] = value
    meta.setdefault("title", page_title(page))
    pdf = meta_content(page, "citation_pdf_url")
    return [pdf] if pdf else []


def landing_pdfs(url, meta, tried, label):
    """PDF URLs advertised by the page at `url`; the URL itself when it already is the PDF."""
    status, body, final = fetch(url, timeout=45)
    if status != 200 or not body:
        error = f"HTTP {status}" if status != "ERR" else body.decode("utf-8", "replace")
        tried.append({"source": label, "url": url, "error": error})
        return []
    if b"%PDF-" in body[:1024]:
        return [final or url]
    meta["landing_url"] = final or url
    return page_pdfs(body.decode("utf-8", "replace"), meta)


def _get_json(url, tried, source):
    status, body, _ = fetch(url, timeout=40)
    if status != 200:
        tried.append({"source": source, "url": url, "error": f"HTTP {status}"})
        return None
    try:
        return json.loads(body)
    except ValueError:
        tried.append({"source": source, "url": url, "error": "non-JSON answer"})
        return None


def crossref_title(doi, tried):
    """Title recorded for a DOI; used when the publisher's page cannot be read."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    data = _get_json(url, tried, "crossref")
    titles = ((data or {}).get("message") or {}).get("title") or []
    return titles[0] if titles else ""


def openalex_pdfs(title, meta, tried):
    """Open-access PDF URLs that OpenAlex lists for the best-matching work."""
    url = "https://api.openalex.org/works?search=" + urllib.parse.quote(title) + "&per_page=5"
    data = _get_json(url, tried, "openalex")
    if data is None:  # anonymous requests are rate-limited under load; one retry is usually enough
        time.sleep(3)
        data = _get_json(url, tried, "openalex")
    works = sorted((data or {}).get("results", []),
                   key=lambda w: _title_score(title, w.get("title")), reverse=True)
    for work in works:
        if _title_score(title, work.get("title")) < 0.6:
            break
        meta["doi"] = meta.get("doi") or (work.get("doi") or "").removeprefix("https://doi.org/")
        pdfs = [loc["pdf_url"] for loc in work.get("locations") or [] if loc.get("pdf_url")]
        oa_url = (work.get("open_access") or {}).get("oa_url")
        if oa_url and oa_url.lower().endswith(".pdf"):
            pdfs.append(oa_url)
        if pdfs:
            return pdfs
    return []


def search_by_title(meta, tried):
    """Candidates for a title: the arXiv preprint, else OpenAlex's open-access copies."""
    title = meta.get("title")
    if not title:
        return []
    arxiv_id = best_title_match(title, arxiv_search(title))
    if arxiv_id:
        meta.update({k: v for k, v in arxiv_meta(arxiv_id).items() if v})
        return arxiv_pdf_urls(meta.get("arxiv_id_full", arxiv_id))
    return openalex_pdfs(title, meta, tried)


def _landing_variants(url):
    """Spellings of `url` under which a site may be indexed: other scheme, with or without `www.`,
    and for OpenReview the forum page of a `pdf?id=` link."""
    parts = urllib.parse.urlsplit(url)
    bare = parts.netloc.removeprefix("www.")
    forum = urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/forum", parts.query, ""))
    variants = [url, forum] if bare == "openreview.net" and parts.path == "/pdf" else [url]
    other = "http" if parts.scheme == "https" else "https"
    variants.append(urllib.parse.urlunsplit((other, parts.netloc, parts.path, parts.query, "")))
    variants.append(urllib.parse.urlunsplit((parts.scheme, bare, parts.path, parts.query, "")))
    return list(dict.fromkeys(variants))


def openalex_by_landing(url, meta, tried):
    """PDF links for the work whose landing page is `url`, as OpenAlex records it.
    Sites that stop automated downloads (OpenReview) are indexed there, with the arXiv copy when there is one."""
    for variant in _landing_variants(url):
        lookup = urllib.parse.quote(f"locations.landing_page_url:{variant}", safe="")
        data = _get_json(f"https://api.openalex.org/works?filter={lookup}&per_page=1", tried, "openalex-landing")
        for work in (data or {}).get("results", []):
            meta["title"] = meta.get("title") or work.get("title")
            meta["doi"] = meta.get("doi") or (work.get("doi") or "").removeprefix("https://doi.org/")
            arxiv_ref = ((work.get("ids") or {}).get("arxiv") or "").rsplit("/", 1)[-1]
            if arxiv_ref:
                meta.update({k: v for k, v in arxiv_meta(arxiv_ref).items() if v})
                meta["arxiv_id_full"] = arxiv_ref
                return arxiv_pdf_urls(arxiv_ref)
            pdfs = [loc["pdf_url"] for loc in work.get("locations") or [] if loc.get("pdf_url")]
            oa_url = (work.get("open_access") or {}).get("oa_url")
            if oa_url and oa_url.lower().endswith(".pdf"):
                pdfs.append(oa_url)
            return pdfs
        if data:  # OpenAlex answered: no work lives at this address
            return []
    return []


def pdf_pages(path):
    """Page count of a PDF: 0 when PyMuPDF is installed but cannot parse the file, None without PyMuPDF."""
    try:
        import fitz  # PyMuPDF; optional
    except ImportError:
        return None
    try:
        with fitz.open(path) as doc:
            return doc.page_count
    except Exception:
        return 0


def _has_eof(path):
    """True when the file ends like a PDF; the fallback check when PyMuPDF is not installed."""
    with open(path, "rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 2048))
        return b"%%EOF" in f.read()


def _saved(path, meta, source=None, pages=None):
    """Outcome for a PDF stored at `path`; `source` is None when an earlier download was reused."""
    return {
        "ok": True,
        "reused": source is None,
        "pdf_path": Path(path).as_posix(),
        "title": meta.get("title"),
        "arxiv_id": meta.get("arxiv_id"),
        "arxiv_version": meta.get("version"),
        "doi": meta.get("doi"),
        "year": meta.get("year"),
        "authors": meta.get("authors", []),
        "abstract": meta.get("summary"),
        "comment": meta.get("comment"),
        "journal_ref": meta.get("journal_ref"),
        "code_links": asset_links(f"{meta.get('comment', '')} {meta.get('summary', '')}"),
        "source_url": source,
        "bytes": Path(path).stat().st_size,
        "pages": pages if pages is not None else pdf_pages(path),
    }


def paper_slug(meta, name=None, arxiv_ref=None):
    """Folder and file name for a paper: explicit name, the arXiv ref the user gave, arXiv id, DOI, or the title."""
    if name:
        return name
    if arxiv_ref or meta.get("arxiv_id"):
        return arxiv_ref or meta["arxiv_id"]
    if meta.get("doi"):
        return slugify("doi " + meta["doi"])
    return slugify(meta.get("title"))


def _with_sidecar(result):
    """Store the outcome as paper.json beside the PDF, where find_assets.py --meta reads it."""
    path = Path(result["pdf_path"]).with_name("paper.json")
    try:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass  # the PDF is what matters; the sidecar is a convenience
    return result


def obtain(query, out="papers", name=None, budget=540.0):
    """Resolve `query` to a readable PDF saved under `out/`; returns the JSON-serialisable outcome."""
    deadline = time.time() + budget
    kind, value = parse_input(query)
    given = value if kind == "arxiv" else None  # the arXiv ref the user gave, version included
    meta, tried, queue, seen = {}, [], [], set()
    Path(out).mkdir(parents=True, exist_ok=True)

    def existing(slug):
        """An earlier download of this paper, when it is still a readable PDF."""
        if not slug:
            return None
        path = Path(out) / slug / f"{slug}.pdf"
        return path if path.is_file() and is_pdf(path) and pdf_pages(path) != 0 else None

    def add(urls, label):
        for item in urls:
            if item and item not in seen:
                seen.add(item)
                queue.append((item, label))

    # An arXiv id or a DOI already names the file, so an earlier download is reused before any request.
    early_slug = name
    if not early_slug and kind == "arxiv":
        early_slug = value
    elif not early_slug and kind == "doi" and not arxiv_id_of_doi(value):
        early_slug = slugify(f"doi {value}")
    found = existing(early_slug)
    sidecar = found.with_name("paper.json") if found else None
    if sidecar and sidecar.is_file():
        try:  # an earlier run stored the metadata along with the PDF: nothing is fetched again
            stored = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
        if stored.get("ok") and stored.get("pdf_path") == found.as_posix():
            return {**stored, "reused": True}

    if kind == "arxiv":
        meta.update(arxiv_meta(value))
        meta["arxiv_id_full"] = value
        add(arxiv_pdf_urls(value), "arxiv")
    elif kind == "doi":
        if arxiv_id_of_doi(value):
            return obtain(f"https://arxiv.org/abs/{arxiv_id_of_doi(value)}", out, name, budget)
        meta["doi"] = value
        add(pdf_urls_for_doi(value), "doi")
        add(landing_pdfs(f"https://doi.org/{value}", meta, tried, "doi-landing"), "doi-landing")
        if not meta.get("title"):
            meta["title"] = crossref_title(value, tried)
    elif kind == "url":
        add(pdf_urls_for_url(value), "url")
        add(landing_pdfs(value, meta, tried, "landing"), "landing")
        add([value], "url-direct")
    else:
        meta["title"] = value

    # An arXiv copy is the usual way out of a paywall, so a title is tried when direct routes fail.
    searched = kind == "title" or not queue
    if searched:
        add(search_by_title(meta, tried), "title-search")
    found = existing(paper_slug(meta, name, given))
    if found:  # downloaded before: keep the file, refresh its metadata
        return _with_sidecar(_saved(found, meta))

    saved, source, info, pages = None, None, None, None
    too_large = False
    index = 0
    while index < len(queue):
        url, label = queue[index]
        index += 1
        # A per-run name keeps concurrent downloads (two papers at once) from writing into one file.
        target = Path(out) / f".download-{os.getpid()}-{uuid.uuid4().hex[:8]}.pdf"
        try:
            info = download(url, target, deadline=deadline)
        except NotPdf as e:
            # A web page came back where a PDF was expected: follow the PDF link it advertises.
            add(page_pdfs(e.html, meta), f"{label}-page")
            tried.append({"source": label, "url": url, "error": "returned a web page, not a PDF"})
        except TooLarge as e:
            tried.append({"source": label, "url": url, "error": str(e)[:300]})
            too_large = True  # the other addresses serve the same file: no point in trying them
            break
        except (DownloadError, OSError) as e:
            tried.append({"source": label, "url": url, "error": str(e)[:300]})
        else:
            pages = pdf_pages(target)
            if pages == 0 or (pages is None and not _has_eof(target)):
                target.unlink(missing_ok=True)
                tried.append({"source": label, "url": url, "error": "the download is not a readable PDF"})
            else:
                saved, source = target, url
                break
        if index == len(queue) and not searched:
            searched = True
            # A page that would not load leaves no title; OpenAlex may still know what the address is.
            resolved = openalex_by_landing(value, meta, tried) if kind == "url" and not meta.get("title") else []
            add(resolved, "openalex-landing")
            if not resolved:
                add(search_by_title(meta, tried), "title-search")

    known = {k: v for k, v in meta.items() if k in ("title", "doi", "arxiv_id", "landing_url", "summary")}
    if saved is None:
        if too_large:
            return {"ok": False, "reason": "the PDF is too large to download within the time budget",
                    "tried": tried, **known,
                    "hint": "Run the script again in the background with a larger budget, "
                            "for example --timeout 3600."}
        return {"ok": False, "reason": "no downloadable PDF was found", "tried": tried, **known,
                **({"hint": hint} if (hint := _hint(tried, value if kind == "doi" else None)) else {})}

    slug = paper_slug(meta, name, given)
    final = Path(out) / slug / f"{slug}.pdf"
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(saved, final)
    return _with_sidecar(_saved(final, meta, source, pages))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download a paper PDF and print its metadata as JSON.")
    parser.add_argument("query", help="arXiv URL or id, DOI, any other URL, or a paper title")
    parser.add_argument("--out", default="papers", help="folder for the PDF, relative to the working directory")
    parser.add_argument("--name", help="folder/file name to use instead of the automatic one")
    parser.add_argument("--timeout", type=float, default=540, help="overall time budget in seconds")
    args = parser.parse_args(argv)
    try:
        result = obtain(args.query, args.out, args.name, args.timeout)
    except KeyboardInterrupt:
        result = {"ok": False, "reason": "interrupted"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
