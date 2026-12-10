#!/usr/bin/env python3
"""Find a paper's code and model weights. Print candidates as JSON.

    python3 find_assets.py --name "BiRefNet" [--name ...] [--arxiv 2401.03407] [--title "Full title"]
                           [--doi 10.x/yyy] [--pdf papers/x/x.pdf] [--meta papers/x/paper.json]
                           [--link URL ...] [--limit 8] [--no-verify] [--full]

Searches ModelScope first, then Hugging Face (through hf-mirror.com when huggingface.co is
unreachable) and GitHub. Every link in the output came from a live API response or from the
paper itself. Each candidate carries its relation to the paper:

  author       released by the paper's authors for this paper: the paper itself presents the link
               as its own (arXiv comment, or wording such as "our code is available at"), the
               authors' README links it, its README declares it the official implementation of the
               paper, or it is named after the paper under an organisation whose page the paper
               links (https://huggingface.co/Qwen, https://modelscope.cn/organization/qwen)
  namesake     the same owner/name as an author repository on another hub, but neither the paper
               nor the authors link it, so it is not confirmed as released by them ("upstream" names
               that repository)
  mirror       a re-upload run by a mirror organisation ("upstream" names the author repository)
  third_party  connected to the paper (it cites the paper, or the paper links it) but neither of the above
  unknown      nothing connects it to the paper beyond its name

A repository the paper merely cites is third_party even when its README cites the paper back.
The model cards of a large organisation cite many of its papers, so for a repository that no
link ties to the paper, a citation is not enough: its name has to carry one of the searched names.
Model repositories that the paper or the authors' READMEs link to are listed even when no name
search returns them ("linked_from" says where the link was seen). A repository the paper links
under a name it no longer has (GitHub follows renames) carries "cited_as" with that address, and
the links in its README are not followed as the authors'. A repository about the paper whose owner
is named after one of the authors, without any link from the paper, is flagged
"author_name_match" and stays third_party. A run normally takes one to two minutes; progress
goes to stderr, the result to stdout. The result holds what a report needs; --full adds the
evidence behind each relation.
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from paper_common import asset_links, clean_url, fetch, fetch_json, host_of

MODELSCOPE_SEARCH = "https://www.modelscope.cn/api/v1/dolphin/models"
MODELSCOPE_DETAIL = "https://www.modelscope.cn/api/v1/models"
MODELSCOPE_WEB = "https://www.modelscope.cn/models"
HF_API = "https://huggingface.co/api"
HF_MIRROR_API = "https://hf-mirror.com/api"
HF_MIRROR_WEB = "https://hf-mirror.com"
GITHUB_API = "https://api.github.com"
GITHUB_SEARCH = "https://api.github.com/search/repositories"
GITHUB_RAW = "https://raw.githubusercontent.com"
HF_PACE = 1.5  # seconds between mirror requests; rapid bursts are answered with HTTP 429
README_TIMEOUT = 25  # seconds; a README that takes longer is left unchecked
VERIFY_TOP = 5  # most-downloaded name-search results per host whose README is fetched
VERIFY_LINKED = 12  # repositories per host linked from the paper or the authors' READMEs
VERIFY_BUDGET = 150.0  # seconds for all README requests together
WINDOW = 220  # characters of paper or README text examined around a link or a citation
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\}]+", re.I)
WEIGHT_FILE = re.compile(r"\.(pth|pt|ckpt|safetensors|bin|gguf|onnx|h5|npz)(\?|$)", re.I)
WEIGHT_HOSTS = ("drive.google.com", "dropbox.com", "zenodo.org", "pan.baidu.com", "aliyundrive",
                "huggingface.co", "hf.co", "modelscope.cn")
HOSTS = ("modelscope", "huggingface", "github")
RELATIONS = ("author", "namesake", "mirror", "third_party", "unknown")
MIRROR_OWNERS = ("modelscope", "ai-modelscope", "mirror", "mirrors")
MODELSCOPE_MISSING = b"10010205001"  # the API's own code for "this model does not exist"
_HF_BASE = {}  # Hugging Face API base per endpoint, filled once per process


def _log(started, message):
    sys.stderr.write(f"[find_assets] {time.monotonic() - started:5.1f}s  {message}\n")
    sys.stderr.flush()


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _bare(arxiv_id):
    return re.sub(r"v\d+$", "", (arxiv_id or "").strip().lower())


def _owner(repo):
    return repo.split("/", 1)[0].lower()


def _name(repo):
    return repo.split("/", 1)[-1].lower()


def _epoch_date(value):
    try:
        return time.strftime("%Y-%m-%d", time.gmtime(int(value)))
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _http_error(status, body):
    try:
        detail = json.loads(body).get("message", "")
    except (ValueError, AttributeError):
        detail = body.decode("utf-8", "replace")[:120]
    return f"HTTP {status}: {detail}"


def _blank(repo, url, host):
    return {"repo": repo, "url": url, "host": host, "downloads": None, "stars": None, "license": None,
            "updated": None, "description": None, "cited": False, "cites": False, "paper_match": False,
            "linked_from": None, "self_reference": False, "official_readme": False,
            "verified": False, "relation": "unknown"}


def self_reference(window):
    """True when the paper's text around a link presents the linked work as the authors' own."""
    return bool(re.search(
        r"available\s+(?:at|on|from|via|here|under|in\b)|publicly\s+available|"
        r"(?:we|our)\s+(?:have\s+)?release[d]?\b|released\s+(?:at|on|the|our)|published\s+(?:at|on)|"
        r"open[- ]sourced?\s+at|(?:hosted|found|accessed|downloaded)\s+(?:at|on|from|via)|"
        r"made\s+public|provided?[^.()]{0,80}\($",
        window or "", re.I))


def readme_declares_official(readme, arxiv_ids=(), doi=None, title=""):
    """True when a README calls itself the official implementation of this paper (not "unofficial")."""
    text = _norm(readme)
    if not text:
        return False
    needles = [_norm(_bare(a)) for a in arxiv_ids] + ([_norm(doi)] if doi else [])
    key = _norm(title)
    if len(key) >= 20:
        needles.append(key)
    for needle in filter(None, needles):
        for hit in re.finditer(re.escape(needle), text):
            window = text[max(0, hit.start() - WINDOW):hit.end() + WINDOW]
            for claim in re.finditer(r"(?<![a-z])official", window):
                before = window[max(0, claim.start() - 6):claim.start()]
                if not re.search(r"(?:non|not|no)\s+$", before):
                    return True
    return False


# ---------------------------------------------------------------- links inside the paper and READMEs


def join_wrapped(text):
    """Re-join URLs that a line break split right after a '/', '-', '_' or similar character."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        while re.search(r"https?://\S*[-/_=?&]$", line) and i + 1 < len(lines):
            m = re.match(r"\s*([A-Za-z0-9_./?=&%-]+)(.*)$", lines[i + 1])
            if not m:
                break
            line, i = line + m.group(1) + m.group(2), i + 1
        out.append(line)
        i += 1
    return "\n".join(out)


NOT_A_WEIGHT = re.compile(r"\.(png|jpe?g|gif|svg|webp|mp4)(\?|$)", re.I)


def weight_hints(text):
    """URLs in a README or paper that plausibly host weights (model hubs, cloud drives, release pages)."""
    hints = []
    for m in URL_RE.finditer(text or ""):
        url = clean_url(m.group(0))
        if url in hints or NOT_A_WEIGHT.search(url):
            continue
        hub = host_of(url) in ("huggingface.co", "hf.co", "modelscope.cn")
        if hub and not hub_repo(url):  # an organisation's front page on a hub is not a model
            continue
        if hub or any(h in host_of(url) for h in WEIGHT_HOSTS) or WEIGHT_FILE.search(url) \
                or "/releases" in url:
            hints.append(url)
    return hints[:15]


def hub_repo(url):
    """("huggingface" | "modelscope", "owner/name") for a model page on those hubs, else None."""
    host, path = host_of(url), urllib.parse.urlsplit(url).path.strip("/")
    if host in ("huggingface.co", "hf.co"):
        m = re.match(r"^(?!docs/|spaces/|datasets/|api/)([^/]+/[^/]+)(?:/|$)", path)
        group = "huggingface"
    elif host == "modelscope.cn":
        m = re.match(r"^models/([^/]+/[^/]+)(?:/|$)", path)
        group = "modelscope"
    else:
        return None
    return (group, m.group(1)) if m else None


HUB_RESERVED = ("docs", "datasets", "spaces", "api", "models", "search", "settings", "login", "logout", "join",
                "organizations", "users", "tasks", "enterprise", "pricing", "huggingface", "front", "brand")


def hub_org(url):
    """("huggingface" | "modelscope", owner) for an organisation's page on a hub, else None."""
    host, path = host_of(url), urllib.parse.urlsplit(url).path.strip("/")
    if host in ("huggingface.co", "hf.co") and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", path) \
            and path.lower() not in HUB_RESERVED:
        return "huggingface", path
    m = re.fullmatch(r"(?:organization|profile)/([A-Za-z0-9][A-Za-z0-9._-]*)", path, re.I)
    return ("modelscope", m.group(1)) if host == "modelscope.cn" and m else None


def _window_around(page, rect, fitz):
    """Text above and beside a link annotation, so the sentence that introduces the link is included."""
    width, half = page.rect.width, page.rect.width / 2
    column = fitz.Rect(0, rect.y0 - 110, half, rect.y1 + 6) if rect.x0 < half \
        else fitz.Rect(half, rect.y0 - 110, width, rect.y1 + 6)
    line = fitz.Rect(0, rect.y0 - 6, width, rect.y1 + 6)
    text = page.get_text("text", clip=column) + " " + page.get_text("text", clip=line)
    return re.sub(r"\s+", " ", text).rsplit("http", 1)[0].strip()


def _scan_pdf(path):
    """(links, link -> nearby text, links in the first page's title block or footnotes) for a PDF.
    The nearby text shows how the paper presents a link; a link printed above the abstract or in a
    footnote of the first page is the authors' own pointer, whatever the wording."""
    urls, contexts, texts, own = set(), {}, [], set()
    try:
        import fitz  # PyMuPDF; optional
        with fitz.open(path) as doc:
            for page in doc:
                texts.append(page.get_text())
                for link in page.get_links():
                    uri = clean_url((link.get("uri") or "").strip())
                    if uri and (asset_links(uri) or weight_hints(uri)):
                        urls.add(uri)
                        rect = fitz.Rect(link["from"])
                        contexts.setdefault(uri, _window_around(page, rect, fitz))
                        height = page.rect.height
                        if page.number == 0 and (rect.y0 < height * 0.3 or rect.y1 > height * 0.85):
                            own.add(uri)
    except ImportError:
        pass
    except Exception:
        urls, contexts, texts, own = set(), {}, [], set()  # PyMuPDF is installed but cannot read this file
    if not texts:  # no PyMuPDF, or the file could not be parsed
        completed = subprocess.run(["pdftotext", path, "-"], capture_output=True, text=True, check=False)
        texts.append(completed.stdout)
    text = join_wrapped("\n".join(texts))
    flat = re.sub(r"\s+", " ", text)
    for m in URL_RE.finditer(flat):
        url = clean_url(m.group(0))
        if asset_links(url) or weight_hints(url):
            urls.add(url)
            contexts.setdefault(url, flat[max(0, m.start() - WINDOW):m.end()])
    return sorted(set(asset_links(text)) | set(weight_hints(text)) | urls), contexts, own


def pdf_links(path):
    """GitHub / model-hub / weight URLs mentioned in a PDF: its link annotations plus wrapped text URLs."""
    return _scan_pdf(path)[0]


def load_meta(path):
    """What find() needs from the paper.json that get_paper.py stores beside a downloaded PDF;
    every field is empty when there is no such file."""
    data = {}
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
    ids = [data["arxiv_id"]] if data.get("arxiv_id") else []
    return {"arxiv_ids": ids, "title": data.get("title") or "", "doi": data.get("doi"),
            "author_links": list(data.get("code_links") or []), "pdf_path": data.get("pdf_path"),
            "authors": list(data.get("authors") or [])}


def readme_cites(readme, arxiv_ids=(), doi=None, title=""):
    """True when a README refers to the paper by arXiv id, DOI or title."""
    text = _norm(readme)
    if not text:
        return False
    if any(_norm(_bare(a)) in text for a in arxiv_ids):
        return True
    if doi and _norm(doi) in text:
        return True
    key = _norm(title)
    return len(key) >= 20 and key in text


# ---------------------------------------------------------------- search each host


def _dedupe(items, limit):
    seen, out = set(), []
    for item in items:
        if item["repo"].lower() not in seen:
            seen.add(item["repo"].lower())
            out.append(item)
    return out[:limit]


def _modelscope_detail(repo):
    """("found", model-dict) | ("missing", None) | ("error", message) for one ModelScope repository."""
    status, body, _ = fetch(f"{MODELSCOPE_DETAIL}/{repo}", timeout=20)
    if status == 404 or (status == 200 and MODELSCOPE_MISSING in body):
        return "missing", None
    if status != 200:
        return "error", f"HTTP {status} for {repo}"
    try:
        data = json.loads(body)
    except ValueError:
        return "error", f"non-JSON answer for {repo}"
    if data.get("Code") == 200 and isinstance(data.get("Data"), dict) and data["Data"].get("Name"):
        return "found", data["Data"]
    return "missing", None


def _modelscope_item(m, arxiv_ids, cited=False):
    repo = f"{m.get('Path')}/{m.get('Name')}"
    related = {_bare(a) for a in m.get("RelatedArxivId") or []}
    license_ = m.get("License") or m.get("LicenseName")
    return {
        **_blank(repo, f"{MODELSCOPE_WEB}/{repo}", "modelscope"),
        "downloads": m.get("Downloads"),
        "stars": m.get("Stars"),
        "license": str(license_).upper() if license_ else None,
        "updated": _epoch_date(m.get("LastUpdatedTime")),
        "paper_match": bool(related & {_bare(a) for a in arxiv_ids}),
        "cited": cited,
        "description": (m.get("ChineseName") or m.get("Description") or "").strip()[:120] or None,
    }


def search_modelscope(name, arxiv_ids=(), limit=8, cited=()):
    """ModelScope models matching `name`, most downloaded first, plus cited GitHub repos hosted there."""
    items, errors, not_found = [], [], []
    body = json.dumps({"PageSize": max(limit * 3, 10), "PageNumber": 1,
                       "SortBy": "DownloadsCount", "Name": name}).encode()
    try:
        data = fetch_json(MODELSCOPE_SEARCH, headers={"Content-Type": "application/json"},
                          timeout=30, method="PUT", data=body)
    except ValueError as e:
        return {"status": "error", "error": str(e)[:200], "items": [], "not_found": []}
    models = ((data.get("Data") or {}).get("Model") or {}).get("Models") or []
    items += [_modelscope_item(m, arxiv_ids) for m in models]
    items.sort(key=lambda item: item["downloads"] or 0, reverse=True)

    github_repos = [urllib.parse.urlsplit(u).path.strip("/") for u in cited if host_of(u) == "github.com"]
    for repo in github_repos[:3]:
        state, payload = _modelscope_detail(repo)
        if state == "missing":
            not_found.append(repo)  # worth reporting: a repository the paper links is not on ModelScope
        elif state == "error":
            errors.append(payload)
        else:
            items.append(_modelscope_item(payload, arxiv_ids, cited=True))
    return {"status": "error" if errors and not items else "ok",
            "error": "; ".join(errors)[:300] or None,
            "items": _dedupe(items, limit * 3), "not_found": not_found}


def _hf_base():
    """Hugging Face API to use: the site itself when it answers, otherwise the mirror."""
    if HF_API not in _HF_BASE or time.monotonic() - _HF_BASE[HF_API][1] > 300:
        try:
            fetch_json(f"{HF_API}/models?limit=1", timeout=5)
            reachable = True
        except ValueError:
            reachable = False
        _HF_BASE[HF_API] = (reachable, time.monotonic())
    return (HF_API, "ok") if _HF_BASE[HF_API][0] else (HF_MIRROR_API, "mirror")


def _huggingface_item(m, arxiv_ids):
    repo = m.get("id") or m.get("modelId")
    tags = {t.lower() for t in m.get("tags") or []}
    license_ = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    return {
        **_blank(repo, f"https://huggingface.co/{repo}", "huggingface"),
        "mirror_url": f"{HF_MIRROR_WEB}/{repo}",
        "downloads": m.get("downloads"),
        "stars": m.get("likes"),
        "license": license_.upper() if license_ else None,
        "updated": (m.get("lastModified") or "")[:10] or None,
        "paper_match": any(f"arxiv:{_bare(a)}" in tags for a in arxiv_ids),
    }


def search_huggingface(name, arxiv_ids=(), limit=8):
    """Hugging Face models matching `name` (and any tagged with the paper's arXiv id)."""
    base, status = _hf_base()
    items, error = [], None
    pool = limit * 3  # more than asked for, so that the merge can choose by owner and name, not by downloads alone
    queries = [f"models?search={urllib.parse.quote(name)}&sort=downloads&direction=-1&full=true&limit={pool}"]
    queries += [f"models?filter=arxiv:{urllib.parse.quote(_bare(a), safe=':')}&limit={pool}"
                for a in arxiv_ids[:1]]
    for query in queries:
        try:
            items += [_huggingface_item(m, arxiv_ids) for m in fetch_json(f"{base}/{query}", timeout=25)]
        except ValueError as e:
            error = str(e)[:200]
        time.sleep(HF_PACE)
    # Models tagged with the paper's arXiv id include the organisation's later work, so the
    # repositories found by name keep their places when the pool is cut.
    items.sort(key=lambda item: (not _matches_name(item["repo"], [name]), -(item["downloads"] or 0)))
    if not items and error:
        return {"status": "error", "error": error, "items": []}
    return {"status": status, "error": error, "items": _dedupe(items, pool)}


def search_github(name, limit=8, _search_url=None):
    """GitHub repositories with `name` in their name, most stars first."""
    url = (f"{_search_url or GITHUB_SEARCH}?q={urllib.parse.quote(name + ' in:name')}"
           f"&sort=stars&order=desc&per_page={min(limit * 3, 50)}")
    headers = {"Accept": "application/vnd.github+json"}
    status, body, _ = fetch(url, timeout=25, headers=headers)
    if status in (403, 429):  # the search API answers a burst of requests with a rate-limit error
        time.sleep(3)
        status, body, _ = fetch(url, timeout=25, headers=headers)
    if status != 200:
        return {"status": "error", "error": _http_error(status, body), "items": []}
    return {"status": "ok", "error": None,
            "items": [_github_item(r) for r in json.loads(body).get("items", [])][:limit * 3]}


def _github_item(r):
    return {
        **_blank(r["full_name"], r["html_url"], "github"),
        "stars": r["stargazers_count"],
        "license": (r.get("license") or {}).get("spdx_id"),
        "updated": (r.get("pushed_at") or "")[:10] or None,
        "archived": r.get("archived"),
        "description": (r.get("description") or "").strip()[:160] or None,
    }


def _github_repo(repo):
    """("found", item) | ("missing", None) | ("error", None) for one GitHub repository."""
    status, body, _ = fetch(f"{GITHUB_API}/repos/{repo}", timeout=20,
                            headers={"Accept": "application/vnd.github+json"})
    if status == 404:
        return "missing", None  # e.g. a repository name that a line break cut short in the PDF
    if status != 200:
        return "error", None
    try:
        return "found", _github_item(json.loads(body))
    except (ValueError, KeyError):
        return "error", None


def _merge(parts, limit, statuses, names=(), preferred=()):
    """Combine per-name results: keep the best status, and of the distinct repositories keep the
    `limit` most relevant. Repositories of `preferred` owners (organisations the paper links) come
    first, then those whose name carries one of `names`; downloads and stars order what is left."""
    items = [item for part in parts for item in part["items"]]
    items.sort(key=lambda item: (_owner(item["repo"]) not in preferred,
                                 not _matches_name(item["repo"], names),
                                 -(item.get("downloads") or item.get("stars") or 0)))
    errors = [part["error"] for part in parts if part.get("error")]
    status = next((s for s in statuses if any(part["status"] == s for part in parts)), "error")
    return {"status": status, "error": "; ".join(e for e in errors if e)[:300] or None,
            "items": _dedupe(items, limit),
            "not_found": sorted({repo for part in parts for repo in part.get("not_found", [])})}


def _lookup_hub(host, repo, arxiv_ids, api_base):
    """Repository details straight from the hub, for a repo that a paper or README links to."""
    try:
        if host == "huggingface":
            return _huggingface_item(fetch_json(f"{api_base}/models/{repo}", timeout=20), arxiv_ids)
        state, payload = _modelscope_detail(repo)
    except ValueError:
        return None
    return _modelscope_item(payload, arxiv_ids) if state == "found" else None


# ---------------------------------------------------------------- confirm that candidates belong to the paper


class _Pacer:
    """Keeps requests to one host at least `seconds` apart, whichever thread makes them."""

    def __init__(self, seconds):
        self.seconds, self.lock, self.last = seconds, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            time.sleep(max(0.0, self.last + self.seconds - time.monotonic()))
            self.last = time.monotonic()


def _readme(host, item, hf_base, pacer):
    """README text of a candidate repository, or "" when it cannot be fetched in time."""
    if host == "github":
        url = f"{GITHUB_RAW}/{item['repo']}/HEAD/README.md"
    elif host == "huggingface":
        pacer.wait()
        url = f"{hf_base}/{item['repo']}/raw/main/README.md"
    else:
        url = f"{MODELSCOPE_DETAIL}/{item['repo']}/repo?Revision=master&FilePath=README.md"
    try:
        status, body, _ = fetch(url, timeout=README_TIMEOUT)
        if status == "ERR":  # a dropped connection or a timeout: worth one more try
            time.sleep(2)
            status, body, _ = fetch(url, timeout=README_TIMEOUT)
        return body.decode("utf-8", "replace") if status == 200 else ""
    except Exception:
        return ""


def _same_repo(url, item):
    """True when `url` is the `owner/name` repository page on `item`'s host."""
    path = urllib.parse.urlsplit(url).path.rstrip("/").lower()
    return host_of(url) == host_of(item["url"]) and path.endswith("/" + item["repo"].lower())


def _verify(jobs, hf_base, arxiv_ids, doi, title, cited, deadline, pacer):
    """Fetch READMEs for (host, item) jobs in parallel and record what they show."""
    def run(host, item):
        if time.monotonic() > deadline:
            return  # left as verified: false rather than holding up the whole run
        item["cited"] = item["cited"] or item["linked_from"] == "paper" \
            or any(_same_repo(u, item) for u in cited)
        readme = _readme(host, item, hf_base, pacer)
        if not readme:
            return  # left as verified: false: nothing was learnt about this repository
        item["cites"] = readme_cites(readme, arxiv_ids, doi, title)
        item["official_readme"] = item["cites"] and readme_declares_official(readme, arxiv_ids, doi, title)
        item["verified"] = True
        item["weight_links"] = weight_hints(readme)

    with ThreadPoolExecutor(max(1, len(jobs))) as pool:
        for future in [pool.submit(run, host, item) for host, item in jobs]:
            future.result()


def _hub_api_base(status):
    return (HF_API if status == "ok" else HF_MIRROR_API).removesuffix("/api")


# ---------------------------------------------------------------- relate candidates to the paper


def _same_owner(a, b):
    # "facebook" and "facebookresearch" name the same organisation; short names match too easily
    return a == b or (min(len(a), len(b)) >= 4 and (a in b or b in a))


def _upstream(author_repos, item):
    """The author repository a mirror was copied from, when its name gives that away."""
    name = _name(item["repo"])
    for repo in author_repos:
        if name == _name(repo) or name.endswith(_name(repo)) or name == repo.lower().replace("/", "-"):
            return repo
    return None


def _is_author(item, anchors, orgs=(), names=()):
    """True for a repository the evidence shows to be the authors' own (anchors are (host, repo) pairs).

    `orgs` are (host, owner) pairs for organisations whose page the paper itself links. A repository
    of theirs is this paper's release when its name carries one of the paper's names: the model
    cards of a large organisation cite many of its papers, so a citation alone does not tell.
    """
    owners = {_owner(repo) for _, repo in anchors}
    same_owner = any(_same_owner(_owner(item["repo"]), o) for o in owners)
    verified_cites = item.get("verified") and (item["cites"] or item["paper_match"])
    from_paper = item["cited"] or item.get("linked_from") == "paper"
    named = _matches_name(item["repo"], names)
    return bool(
        (item["host"], item["repo"]) in anchors
        or ((item["host"], _owner(item["repo"])) in orgs and named)
        # a README also links the authors' other models, which are not this paper's release
        or (item.get("linked_from") == "author_readme" and (named or item["cites"] or item["paper_match"]))
        or (from_paper and (item.get("self_reference") or same_owner))
        # on a hub where anyone can register a namesake, an unlinked repository must be checked
        or (item["host"] != "modelscope" and verified_cites and same_owner and named)
    )


def classify(items, author_repos, orgs=(), names=()):
    """Set each candidate's "relation" (see the module docstring), anchored on the author repositories.

    `items` should hold the candidates of every host: an author repository found on one hub is
    what identifies its namesakes on another hub. `author_repos` holds (host, repository) pairs;
    a bare repository name stands for the paper's own GitHub link to it. `orgs` and `names` are
    as in _is_author().
    """
    if author_repos and isinstance(next(iter(author_repos)), tuple):
        anchors = set(author_repos)
    else:
        names_ = {item["repo"] for item in items}
        anchors = {(item["host"], item["repo"]) for item in items if item["repo"] in set(author_repos)} \
            | {("github", repo) for repo in author_repos if repo not in names_}
    authored = {(item["host"], item["repo"]) for item in items
                if _is_author(item, anchors, orgs, names)}
    authored_repos = {repo for _, repo in anchors | authored}
    for item in items:
        related = (item["cited"] or item["cites"] or item["paper_match"]
                   or item.get("linked_from") == "paper")
        upstream = _upstream(sorted(authored_repos), item)
        if (item["host"], item["repo"]) in authored:
            item["relation"] = "author"
        elif related and _owner(item["repo"]) in MIRROR_OWNERS:
            item["relation"], item["upstream"] = "mirror", upstream
        elif (item["cites"] or item["paper_match"]) and upstream \
                and (item["host"], upstream) not in authored:
            item["relation"], item["upstream"] = "namesake", upstream
        else:
            item["relation"] = "third_party" if related else "unknown"


def _plain(text):
    """Lower-case letters and digits only, accents dropped: names to compare account names with."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _matches_name(repo, names):
    """True when one of the searched names is part of the repository's name ("Qwen2.5-VL" in "Qwen2.5-VL-7B")."""
    text = re.sub(r"[^a-z0-9]+", " ", repo.lower())
    return any(re.sub(r"[^a-z0-9]+", " ", n.lower()).strip() in text for n in names if n and n.strip())


def _about(item, names):
    """True when something other than a link shows that a repository belongs to this paper."""
    return bool(item["cites"] or item["paper_match"] or _matches_name(item["repo"], names))


def author_name_match(item, authors, names=()):
    """True for a repository about the paper whose owner is named after one of the paper's authors.
    The paper does not link it, so this is a clue for the reader, not proof that the authors own it."""
    if not (item["cites"] or item["paper_match"] or _matches_name(item["repo"], names)):
        return False
    owner = _plain(_owner(item["repo"]))  # account names often end in digits: ZhengPeng7
    return len(owner) >= 5 and any(re.fullmatch(re.escape(_plain(name)) + r"\d*", owner) for name in authors)


def rank(items):
    """Author repos first, then mirrors, third-party repos and unverified name matches.
    Repositories named after an author come before the others of the same relation."""
    return sorted(items, key=lambda item: (RELATIONS.index(item["relation"]),
                                           not item.get("author_name_match"),
                                           -(item.get("downloads") or item.get("stars") or 0)))


def relation_counts(items):
    counts = dict.fromkeys(RELATIONS, 0)
    for item in items:
        counts[item["relation"]] += 1
    return counts


def _linked_repos(host, items, authors, cited):
    """owner/name repositories on `host` that the paper or the authors' READMEs link to."""
    wanted = {}
    for url in cited:
        hit = hub_repo(url)
        if hit and hit[0] == host:
            wanted[hit[1]] = "paper"
    for item in items:
        if item["repo"] in authors:
            for url in item.get("weight_links") or []:
                hit = hub_repo(url)
                if hit and hit[0] == host:
                    wanted.setdefault(hit[1], "author_readme")
    return wanted


def find(names, arxiv_ids=(), doi=None, title="", cited=(), pdf=None, limit=8, verify=True,
         author_links=(), authors=()):
    """Search every host for `names` and confirm the top candidates against the paper.

    `author_links` are URLs the authors themselves give (the arXiv comment, say); a link found in
    the PDF counts the same way when the surrounding text presents it as the authors' own work.
    `authors` are the paper's author names; a repository about the paper that is named after one
    of them gets `author_name_match`, which ranks it first among the repositories of its relation.
    """
    started = time.monotonic()
    scanned, contexts, own = _scan_pdf(pdf) if pdf else ([], {}, set())
    cited = list(cited) + scanned
    # The authors' own pointers: URLs given outside the PDF (the arXiv comment), links the paper's
    # wording presents as its own, and links printed in the first page's title block or footnotes.
    presented = {url for url in cited
                 if url in set(author_links) or url in own or self_reference(contexts.get(url))}
    presented_repos = set()
    for url in presented:
        hit = hub_repo(url) or (("github", urllib.parse.urlsplit(url).path.strip("/"))
                                if host_of(url) == "github.com" else None)
        if hit:
            presented_repos.add((hit[0], hit[1].lower()))
    # Some papers link the authors' organisation page on a hub instead of single repositories. Such a
    # page stands for the authors when the paper prints it in its title block or presents it as theirs.
    orgs = set()
    for url in cited:
        hit = hub_org(url)
        if hit and (url in own or url in set(author_links) or self_reference(contexts.get(url))):
            orgs.add((hit[0], hit[1].lower()))
    preferred = {}  # owners per host whose repositories are listed first when results are cut
    for host, repo in orgs | presented_repos:
        preferred.setdefault(host, set()).add(_owner(repo))
    linked = {host: [] for host in HOSTS + ("other",)}
    for url in cited:
        host = host_of(url)
        group = "github" if host == "github.com" else "huggingface" if host in ("huggingface.co", "hf.co") \
            else "modelscope" if host == "modelscope.cn" else "other"
        if url not in linked[group]:
            linked[group].append(url)

    with ThreadPoolExecutor(3) as pool:
        futures = {
            "modelscope": pool.submit(lambda: _merge([search_modelscope(n, arxiv_ids, limit, cited)
                                                      for n in names], limit, ("ok",), names,
                                                      preferred.get("modelscope", set()))),
            "huggingface": pool.submit(lambda: _merge([search_huggingface(n, arxiv_ids, limit)
                                                       for n in names], limit, ("ok", "mirror"), names,
                                                      preferred.get("huggingface", set()))),
            "github": pool.submit(lambda: _merge([search_github(n, limit) for n in names], limit, ("ok",), names,
                                                 preferred.get("github", set()))),
        }
        results = {host: future.result() for host, future in futures.items()}
    _log(started, "searches done: " + ", ".join(f"{h} {results[h]['status']}" for h in HOSTS))

    top = [(host, item) for host in HOSTS for item in results[host]["items"][:VERIFY_TOP]]

    # A repository the paper links matters even when a name search does not list it. The API
    # confirms it exists (a line break can cut a name short in the PDF text) and adds its details.
    known = {item["repo"].lower(): item for item in results["github"]["items"]}
    repos = [urllib.parse.urlsplit(u).path.strip("/") for u in linked["github"]]
    with ThreadPoolExecutor(4) as pool:
        looked_up = list(pool.map(_github_repo, repos))
    for repo, (state, item) in zip(repos, looked_up):
        if repo.count("/") != 1 or state == "missing":
            continue
        # GitHub answers under a repository's new name after a rename (QwenLM/Qwen2.5-VL is now
        # QwenLM/Qwen3-VL), so the address the paper gives is kept as "cited_as".
        item = known.get(repo.lower()) or known.get((item or {}).get("repo", "").lower()) \
            or item or _blank(repo, f"https://github.com/{repo}", "github")
        if item["repo"].lower() != repo.lower():
            item["cited_as"] = repo
        if item["repo"].lower() not in known:
            known[item["repo"].lower()] = item
            results["github"]["items"].insert(0, item)
        item["linked_from"] = item["linked_from"] or "paper"

    everything = [item for host in HOSTS for item in results[host]["items"]]
    for item in everything:
        item["cited"] = item["linked_from"] == "paper" or any(_same_repo(u, item) for u in cited)
        item["self_reference"] = (item["host"], item["repo"].lower()) in presented_repos

    if verify:
        hf_base = _hub_api_base(results["huggingface"]["status"])
        deadline, pacer = started + VERIFY_BUDGET, _Pacer(HF_PACE)
        jobs = top + [(host, item) for host in HOSTS for item in results[host]["items"] if item["linked_from"]]
        _verify(jobs, hf_base, arxiv_ids, doi, title, cited, deadline, pacer)
        # Further down the search results, repositories of the authors' own organisation still
        # tell the user about further releases, so they are checked too.
        owners = {_owner(repo) for _, repo in _anchors(everything, names)}
        extra = [(item["host"], item) for item in everything if not item["verified"]
                 and any(_same_owner(_owner(item["repo"]), o) for o in owners)][:VERIFY_LINKED]
        _verify(extra, hf_base, arxiv_ids, doi, title, cited, deadline, pacer)
        _log(started, f"READMEs checked for {sum(i['verified'] for _, i in jobs + extra)} repositories")

        # Models the paper or the authors' own READMEs point to complete the picture (a whole
        # model family is rarely returned by a name search), so they are looked up directly.
        anchors = _anchors(everything, names)
        # A repository renamed since the paper linked it may now describe other work, so the links in
        # its README are not followed as the authors' links for this paper.
        renamed = {item["repo"] for item in everything if item.get("cited_as")}
        author_names = {repo for _, repo in anchors if repo not in renamed}
        api_base = hf_base + "/api"
        for host in ("modelscope", "huggingface"):
            listed = {item["repo"].lower(): item for item in results[host]["items"]}
            jobs = []
            owners = {_owner(repo) for repo in author_names}
            wanted = _linked_repos(host, everything, author_names, cited)
            # the authors' own models first; base models and other links from the paper come after
            wanted = sorted(wanted.items(), key=lambda pair: not any(
                _same_owner(_owner(pair[0]), o) for o in owners))
            for repo, origin in wanted[:VERIFY_LINKED]:
                if repo.lower() in listed:
                    listed[repo.lower()]["linked_from"] = listed[repo.lower()]["linked_from"] or origin
                    continue
                item = _lookup_hub(host, repo, arxiv_ids, api_base)
                if item:
                    item["linked_from"] = origin
                    results[host]["items"].append(item)
                    jobs.append((host, item))
            _verify(jobs, hf_base, arxiv_ids, doi, title, cited, deadline, pacer)

    everything = [item for host in HOSTS for item in results[host]["items"]]
    anchors = _anchors(everything, names)
    evidence = []
    if anchors:
        evidence.append("Author repositories are those the paper presents as its own, those the authors' "
                        "READMEs link, and those whose README declares them the official implementation")
    if orgs:
        evidence.append("repositories named after the paper under an organisation whose page the paper "
                        "links are the authors' as well")
    basis = "; ".join(evidence) + "." if evidence else \
        "No statement from the paper or its authors was found; repositories that the paper links " \
        "and that cite the paper back are treated as the authors'."
    if not anchors:  # weaker evidence only: mutual links between the paper and a repository
        anchors = {(i["host"], i["repo"]) for i in everything if i["cited"] and i["cites"]}
    classify(everything, anchors, orgs, names)
    for item in everything:  # the clue adds something only where the link evidence ran out
        if authors and item["relation"] in ("third_party", "unknown") and author_name_match(item, authors, names):
            item["author_name_match"] = True
    for host in HOSTS:
        results[host]["items"] = rank(results[host]["items"])
    summary = {host: relation_counts(results[host]["items"]) for host in HOSTS}
    _log(started, "done")
    return {"paper_links": linked, "author_links": sorted(presented), "relation_basis": basis,
            "summary": summary, **results}


REPORT_FIELDS = ("repo", "url", "relation", "stars", "downloads", "upstream", "mirror_url", "archived",
                 "author_name_match", "cited_as")


def _brief_item(item):
    out = {key: item[key] for key in REPORT_FIELDS if item.get(key)}
    out["weight_links"] = (item.get("weight_links") or [])[:6]
    if item.get("verified") is False:
        out["verified"] = False  # the README was not read, so the relation rests on less evidence
    return out


def brief(result):
    """The parts of a result a report is written from; the evidence behind each relation stays in the full result."""
    return {**result, **{host: {**result[host], "items": [_brief_item(item) for item in result[host]["items"]]}
                         for host in HOSTS if host in result}}


def _anchors(items, names=()):
    """(host, repository) pairs known to be the authors', from what the paper or its authors state.

    A re-upload carries a copy of the authors' README, which still says "official", so that claim
    is trusted only under the authors' own organisation name once that name is known.
    """
    strong = {(i["host"], i["repo"]) for i in items
              if i.get("self_reference") or (i.get("linked_from") == "author_readme" and _about(i, names))}
    owners = {_owner(repo) for _, repo in strong}
    declared = {(i["host"], i["repo"]) for i in items
                if i.get("official_readme") and i["cites"] and _owner(i["repo"]) not in MIRROR_OWNERS}
    if strong:
        return strong | {a for a in declared if any(_same_owner(_owner(a[1]), o) for o in owners)}
    if declared:
        linked = {a for a in declared if any(i["cited"] and (i["host"], i["repo"]) == a for i in items)}
        return linked or declared
    return set()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find a paper's code repositories and model weights.")
    parser.add_argument("--name", action="append", default=[], help="model or method name to search for (repeatable)")
    parser.add_argument("--arxiv", action="append", default=[], help="arXiv id of the paper")
    parser.add_argument("--doi", help="DOI of the paper")
    parser.add_argument("--title", default="", help="full title of the paper")
    parser.add_argument("--pdf", help="PDF to scan for code and weight links")
    parser.add_argument("--meta", help="paper.json written by get_paper.py (adds title, ids, links, PDF path)")
    parser.add_argument("--author-link", action="append", default=[],
                        help="URL the authors themselves give, such as in the arXiv comment (repeatable)")
    parser.add_argument("--link", action="append", default=[], help="URL the paper gives (repeatable)")
    parser.add_argument("--limit", type=int, default=8, help="candidates per host")
    parser.add_argument("--no-verify", action="store_true", help="skip fetching READMEs")
    parser.add_argument("--full", action="store_true",
                        help="also print the evidence behind each relation, not only what a report needs")
    args = parser.parse_args(argv)
    meta = load_meta(args.meta)
    result = find(args.name, args.arxiv + meta["arxiv_ids"], args.doi or meta["doi"],
                  args.title or meta["title"], args.link, args.pdf or meta["pdf_path"], args.limit,
                  not args.no_verify, args.author_link + meta["author_links"], meta["authors"])
    print(json.dumps(result if args.full else brief(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
