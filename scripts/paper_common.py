"""Helpers shared by get_paper.py and find_assets.py (standard library only)."""
import http.client
import json
import re
import urllib.error
import urllib.request

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36"
NETWORK_ERRORS = (OSError, urllib.error.URLError, http.client.HTTPException)
ASSET_HOSTS = "github\\.com|huggingface\\.co|hf\\.co|modelscope\\.cn|gitee\\.com"
ASSET_URL = re.compile(
    rf"https?://(?:www\.)?(?:{ASSET_HOSTS})/[^\s<>\"'()\[\]{{}}，。；：、）》】]+", re.I
)


def http_open(url, headers=None, timeout=60, method=None, data=None):
    """Open a URL with this skill's User-Agent. Network failures propagate as NETWORK_ERRORS."""
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Accept-Encoding": "identity", **(headers or {})},
        method=method, data=data,
    )
    return urllib.request.urlopen(req, timeout=timeout)


def fetch(url, headers=None, timeout=60, method=None, data=None, limit=None):
    """Return (status, body, final_url). status is "ERR" when the request could not complete."""
    try:
        with http_open(url, headers, timeout, method, data) as r:
            return r.status, (r.read(limit) if limit else r.read()), r.geturl()
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000], url
    except NETWORK_ERRORS as e:
        return "ERR", repr(e)[:200].encode(), url


def fetch_json(url, headers=None, timeout=60, method=None, data=None):
    """GET (or PUT/POST) JSON. Raises ValueError when the server does not answer 200 with JSON."""
    status, body, _ = fetch(url, headers, timeout, method, data)
    if status != 200:
        raise ValueError(f"HTTP {status} from {url}: {body[:120]!r}")
    try:
        return json.loads(body)
    except ValueError as e:
        raise ValueError(f"Non-JSON answer from {url}: {body[:120]!r}") from e


def clean_url(url):
    """Drop punctuation that a sentence wraps around a URL, and brackets left unbalanced."""
    url = url.rstrip(".,;:!?'\"")
    for pair in ("{}", "()", "[]"):
        while url.endswith(pair):  # an empty pair at the end is never part of the address
            url = url[:-2]
    for opener, closer in [("(", ")"), ("[", "]"), ("{", "}")]:
        while url.endswith(closer) and url.count(closer) > url.count(opener):
            url = url[:-1]
        while url.endswith(opener) and url.count(opener) > url.count(closer):
            url = url[:-1]
    return url


def asset_links(text):
    """GitHub / Hugging Face / ModelScope / Gitee URLs inside free text, in order of appearance."""
    seen, links = set(), []
    for m in ASSET_URL.finditer(text or ""):
        link = clean_url(m.group(0))
        if link not in seen:
            seen.add(link)
            links.append(link)
    return links


def host_of(url):
    m = re.match(r"https?://([^/]+)", url or "")
    return (m.group(1) if m else "").lower().removeprefix("www.")
