"""Tests for get_paper.py. Run: python3 -m unittest discover -s tests -v"""
import http.server
import pathlib
import sys
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import get_paper as gp  # noqa: E402

PDF_BYTES = b"%PDF-1.5\n" + bytes(range(256)) * 4096 + b"\n%%EOF\n"  # ~1 MiB


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _payload(self):
        return self.server.payload

    def _write_head(self, status, length, extra=()):
        if self.server.refuse:  # some sites answer automated requests with 403
            status, length = self.server.refuse, 0
        self.send_response(status)
        self.send_header("Content-Type", self.server.content_type)
        self.send_header("Content-Length", str(length))
        for k, v in extra:
            self.send_header(k, v)
        if self.server.support_range:
            self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        return status

    def do_HEAD(self):
        self._write_head(self.server.head_status, len(self._payload()))

    def do_GET(self):
        data = self._payload()
        rng = self.headers.get("Range")
        if not rng or not self.server.support_range:
            if self._write_head(200, len(data)) == 200 and not self.server.drop_all:
                self.wfile.write(data)
            self.close_connection = True
            return
        a, _, b = rng.removeprefix("bytes=").partition("-")
        a = int(a)
        b = min(int(b) if b else len(data) - 1, len(data) - 1)
        self._write_head(206, b - a + 1, [("Content-Range", f"bytes {a}-{b}/{len(data)}")])
        if self.server.dropped < self.server.drop_first or self.server.drop_all:
            self.server.dropped += 1
            self.wfile.write(data[a : a + max(1, (b - a + 1) // 2)])
            self.close_connection = True
            return
        self.wfile.write(data[a : b + 1])

    def log_message(self, *args):
        pass


class _QuietServer(http.server.ThreadingHTTPServer):
    refuse = 0  # status returned for every request instead of 200
    head_status = 200

    def handle_error(self, *args):
        pass


class FakeServer:
    def __init__(self, payload, support_range=True, drop_first=0, drop_all=False,
                 content_type="application/pdf", head_status=200, refuse=0):
        self.httpd = _QuietServer(("127.0.0.1", 0), _Handler)
        self.httpd.payload = payload
        self.httpd.support_range = support_range
        self.httpd.drop_first = drop_first
        self.httpd.drop_all = drop_all
        self.httpd.dropped = 0
        self.httpd.content_type = content_type
        self.httpd.head_status = head_status
        self.httpd.refuse = refuse
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self):
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/paper.pdf"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = pathlib.Path(self.tmp.name) / "out" / "paper.pdf"

    def tearDown(self):
        self.tmp.cleanup()

    def _download(self, server, **kw):
        kw.setdefault("backoff", 0)
        return gp.download(server.url, self.dest, **kw)

    def test_parallel_download_matches_original(self):
        srv = FakeServer(PDF_BYTES)
        try:
            info = self._download(srv, connections=4)
        finally:
            srv.close()
        self.assertEqual(self.dest.read_bytes(), PDF_BYTES)
        self.assertGreater(info["connections"], 1)
        self.assertFalse(self.dest.with_name("paper.pdf.part").exists())

    def test_small_file_uses_single_connection(self):
        srv = FakeServer(PDF_BYTES[:10240])
        try:
            info = self._download(srv, connections=4)
        finally:
            srv.close()
        self.assertEqual(info["connections"], 1)
        self.assertEqual(self.dest.read_bytes(), PDF_BYTES[:10240])

    def test_server_without_range_support_falls_back_to_single_stream(self):
        srv = FakeServer(PDF_BYTES, support_range=False)
        try:
            info = self._download(srv, connections=4)
        finally:
            srv.close()
        self.assertEqual(info["connections"], 1)
        self.assertEqual(self.dest.read_bytes(), PDF_BYTES)

    def test_refused_head_request_falls_back_to_single_stream(self):
        srv = FakeServer(PDF_BYTES, head_status=403)
        try:
            info = self._download(srv, connections=4)
        finally:
            srv.close()
        self.assertEqual(info["connections"], 1)
        self.assertEqual(self.dest.read_bytes(), PDF_BYTES)

    def test_file_too_large_for_the_time_budget_is_refused_before_downloading(self):
        # A 40 MB paper at the speeds seen here needs about 17 minutes: waiting for the budget to run
        # out would waste the first nine of them.
        srv = FakeServer(PDF_BYTES)
        try:
            with self.assertRaises(gp.TooLarge) as ctx:
                gp.download(srv.url, self.dest, deadline=time.time() + 1)  # 1 MiB needs about 26 s at 40 KB/s
        finally:
            srv.close()
        self.assertIn("time budget", str(ctx.exception))
        self.assertFalse(self.dest.with_name("paper.pdf.part").exists())

    def test_refused_download_raises_download_error(self):
        srv = FakeServer(PDF_BYTES, refuse=403)
        try:
            with self.assertRaises(gp.DownloadError):
                self._download(srv, attempts=2)
        finally:
            srv.close()
        self.assertFalse(self.dest.exists())

    def test_resumes_after_dropped_connections(self):
        srv = FakeServer(PDF_BYTES, drop_first=3)
        try:
            self._download(srv, connections=4, attempts=6)
            self.assertEqual(srv.httpd.dropped, 3)
        finally:
            srv.close()
        self.assertEqual(self.dest.read_bytes(), PDF_BYTES)

    def test_html_instead_of_pdf_raises_not_pdf(self):
        html = b"<html><head><meta name='citation_pdf_url' content='http://x/y.pdf'></head></html>"
        srv = FakeServer(html, content_type="text/html; charset=utf-8")
        try:
            with self.assertRaises(gp.NotPdf) as ctx:
                self._download(srv)
        finally:
            srv.close()
        self.assertIn("citation_pdf_url", ctx.exception.html)
        self.assertFalse(self.dest.exists())

    def test_garbage_that_never_completes_raises_download_error(self):
        srv = FakeServer(PDF_BYTES, drop_all=True)
        try:
            with self.assertRaises(gp.DownloadError):
                self._download(srv, connections=2, attempts=3)
        finally:
            srv.close()
        self.assertFalse(self.dest.exists())

    def test_extra_bytes_in_a_range_response_are_not_written(self):
        class Oversending(_Handler):
            def do_GET(self):
                data = self._payload()
                a, _, b = self.headers["Range"].removeprefix("bytes=").partition("-")
                a, b = int(a), int(b)
                self._write_head(206, b - a + 1 + 40, [("Content-Range", f"bytes {a}-{b}/{len(data)}")])
                self.wfile.write(data[a : b + 1] + b"!" * 40)  # more bytes than the range asked for

        httpd = _QuietServer(("127.0.0.1", 0), Oversending)
        httpd.payload, httpd.support_range, httpd.drop_first, httpd.drop_all = PDF_BYTES, True, 0, False
        httpd.dropped, httpd.content_type = 0, "application/pdf"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            target = pathlib.Path(self.tmp.name) / "range.bin"
            fd = os.open(target, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                gp._fetch_range(fd, f"http://127.0.0.1:{httpd.server_address[1]}/x", 0, 1000, 1099,
                                [0], attempts=2, timeout=10, backoff=0, deadline=None)
            finally:
                os.close(fd)
            written = target.read_bytes()
            self.assertEqual(written[1000:1100], PDF_BYTES[1000:1100])
            self.assertEqual(len(written), 1100)  # nothing beyond the requested range
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_existing_file_is_not_downloaded_again(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(b"%PDF-1.4\nold\n%%EOF")
        info = gp.download("http://127.0.0.1:1/never-reached.pdf", self.dest)
        self.assertTrue(info["skipped"])


class ParseInputTests(unittest.TestCase):
    def test_arxiv_forms(self):
        for text in ["https://arxiv.org/abs/2401.03407",
                     "https://export.arxiv.org/abs/2401.03407", "arXiv:2401.03407",
                     "https://huggingface.co/papers/2401.03407", "https://www.alphaxiv.org/abs/2401.03407"]:
            with self.subTest(text=text):
                self.assertEqual(gp.parse_input(text), ("arxiv", "2401.03407"))
        self.assertEqual(gp.parse_input("2401.03407"), ("arxiv", "2401.03407"))
        self.assertEqual(gp.parse_input("cs/0112017"), ("arxiv", "cs/0112017"))

    def test_versioned_links_download_that_version(self):
        for text in ["https://arxiv.org/abs/2401.03407v7", "arxiv.org/pdf/2401.03407v2", "2401.03407v1"]:
            with self.subTest(text=text):
                self.assertEqual(gp.parse_input(text)[0], "arxiv")
                self.assertIn("v", gp.parse_input(text)[1])

    def test_doi_forms(self):
        for text in ["https://doi.org/10.18653/v1/N19-1423", "http://dx.doi.org/10.1038/s41586-021-03819-2",
                     "10.1038/s41586-021-03819-2", "doi:10.1109/CVPR.2016.90"]:
            with self.subTest(text=text):
                self.assertEqual(gp.parse_input(text), ("doi", text.split("10.", 1)[1].join(["10.", ""])))

    def test_other_urls(self):
        self.assertEqual(gp.parse_input("https://openreview.net/forum?id=abc"),
                         ("url", "https://openreview.net/forum?id=abc"))

    def test_title(self):
        self.assertEqual(gp.parse_input("  Attention is all you need "), ("title", "Attention is all you need"))


class HtmlTests(unittest.TestCase):
    def test_pdf_url_attribute_orders_and_quotes(self):
        cases = [
            '<meta name="citation_pdf_url" content="https://a/x.pdf">',
            "<meta content='https://a/x.pdf' name='citation_pdf_url'>",
            '<meta content="https://a/x.pdf" name=citation_pdf_url>',
            '<meta name= citation_pdf_url content = "https://a/x.pdf">',
        ]
        for html in cases:
            with self.subTest(html=html):
                self.assertEqual(gp.meta_content(html, "citation_pdf_url"), "https://a/x.pdf")

    def test_meta_content_missing(self):
        self.assertIsNone(gp.meta_content("<html><head></head></html>", "citation_pdf_url"))

    def test_meta_content_unescapes_entities(self):
        html = '<meta name="citation_title" content="A &amp; B: &#39;quoted&#39;">'
        self.assertEqual(gp.meta_content(html, "citation_title"), "A & B: 'quoted'")

    def test_page_title_fallback(self):
        self.assertEqual(gp.page_title("<html><head><title> Some Paper  | arXiv </title></head></html>"),
                         "Some Paper | arXiv")

    def test_browser_check_page_is_not_a_paper_title(self):
        for title in ("Verifying your browser | OpenReview", "Just a moment...",
                      "Attention Required! | Cloudflare", "Access Denied"):
            with self.subTest(title=title):
                self.assertEqual(gp.page_title(f"<html><head><title>{title}</title></head><body>x</body></html>"), "")


class ArxivAtomTests(unittest.TestCase):
    ATOM = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
    <entry><id>http://arxiv.org/abs/2401.03407v7</id>
    <title>Bilateral Reference for  High-Resolution
    Dichotomous Image Segmentation</title>
    <summary>  We propose a  network. </summary>
    <author><name>A. Cheng</name></author><author><name>X. Zhang</name></author>
    <published>2024-01-08T18:59:40Z</published>
    <arxiv:comment>Code: https://github.com/ZhengPeng7/BiRefNet</arxiv:comment>
    <arxiv:journal_ref>CAAI AIR 2024</arxiv:journal_ref>
    <arxiv:doi>10.48550/arXiv.2401.03407</arxiv:doi>
    <link title="pdf" href="http://arxiv.org/pdf/2401.03407v7"/>
    </entry></feed>"""

    def test_parses_entry(self):
        entries = gp.parse_arxiv_atom(self.ATOM)
        self.assertEqual(len(entries), 1)
        e = entries[0]
        self.assertEqual(e["arxiv_id"], "2401.03407")
        self.assertEqual(e["version"], "v7")
        self.assertEqual(e["title"], "Bilateral Reference for High-Resolution Dichotomous Image Segmentation")
        self.assertEqual(e["summary"], "We propose a network.")
        self.assertEqual(e["authors"], ["A. Cheng", "X. Zhang"])
        self.assertEqual(e["year"], 2024)
        self.assertEqual(e["comment"], "Code: https://github.com/ZhengPeng7/BiRefNet")
        self.assertEqual(e["journal_ref"], "CAAI AIR 2024")
        self.assertEqual(e["doi"], "10.48550/arXiv.2401.03407")
        self.assertEqual(e["code_links"], ["https://github.com/ZhengPeng7/BiRefNet"])

    def test_empty_feed(self):
        self.assertEqual(gp.parse_arxiv_atom("<feed></feed>"), [])


class CandidateTests(unittest.TestCase):
    def test_pdf_urls_from_url(self):
        self.assertEqual(gp.pdf_urls_for_url("https://aclanthology.org/N19-1423/"),
                         ["https://aclanthology.org/N19-1423.pdf"])
        self.assertEqual(gp.pdf_urls_for_url("https://openreview.net/forum?id=TggsG1CRQAw"),
                         ["https://openreview.net/pdf?id=TggsG1CRQAw"])
        self.assertEqual(gp.pdf_urls_for_url("https://example.org/paper.pdf"),
                         ["https://example.org/paper.pdf"])
        self.assertEqual(gp.pdf_urls_for_url("https://example.org/landing"), [])

    def test_acl_doi(self):
        self.assertEqual(gp.pdf_urls_for_doi("10.18653/v1/N19-1423"), ["https://aclanthology.org/N19-1423.pdf"])
        self.assertEqual(gp.pdf_urls_for_doi("10.48550/arXiv.2401.03407"), [])

    def test_arxiv_doi_is_detected(self):
        self.assertEqual(gp.arxiv_id_of_doi("10.48550/arXiv.2401.03407"), "2401.03407")
        self.assertIsNone(gp.arxiv_id_of_doi("10.1038/s41586-021-03819-2"))

    def test_arxiv_pdf_urls(self):
        self.assertEqual(gp.arxiv_pdf_urls("2401.03407"),
                         ["https://arxiv.org/pdf/2401.03407", "https://export.arxiv.org/pdf/2401.03407"])
        self.assertEqual(gp.arxiv_pdf_urls("2401.03407v2")[0], "https://arxiv.org/pdf/2401.03407v2")

    def test_title_match_uses_similarity(self):
        self.assertEqual(gp.best_title_match("An Image is Worth 16x16 Words: Transformers for Image Recognition",
                                             [{"title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
                                               "arxiv_id": "2010.11929"},
                                              {"title": "A Completely Different Article About Cats", "arxiv_id": "2001.00001"}]),
                         "2010.11929")
        self.assertIsNone(gp.best_title_match("An Image is Worth 16x16 Words",
                                              [{"title": "A Completely Different Article About Cats", "arxiv_id": "2001.00001"}]))

    def test_slugify(self):
        self.assertEqual(gp.slugify("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"),
                         "an-image-is-worth-16x16-words-transformers-for")
        self.assertEqual(gp.slugify("图像分割 BiRefNet（高分辨率）"), "birefnet")
        self.assertEqual(gp.slugify("---"), "paper")


ATOM_RESNET = """<feed><entry><id>http://arxiv.org/abs/1512.03385v1</id>
<title>Deep Residual Learning for Image Recognition</title><summary>We present residual nets.</summary>
<published>2015-12-10T18:40:17Z</published></entry></feed>"""


class ObtainTests(unittest.TestCase):
    """obtain() with the network replaced: the routes it takes and the names it gives files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.downloaded = []
        self._cwd = os.getcwd()
        os.chdir(self.root)

    def tearDown(self):
        os.chdir(self._cwd)
        self.tmp.cleanup()

    def _run(self, query, pages):
        def fake_fetch(url, timeout=None, **_):
            if "crossref.org" in url:
                body = {"message": {"title": ["Deep Residual Learning for Image Recognition"]}}
                return 200, json.dumps(body).encode(), url
            if "export.arxiv.org" in url:
                return 200, ATOM_RESNET.encode(), url
            return pages.get(url, (202, b"", url))

        def fake_download(url, dest, **_):
            self.downloaded.append(url)
            pathlib.Path(dest).write_bytes(PDF_BYTES[:5000])
            return {"bytes": 5000, "connections": 1, "seconds": 0.1}

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", fake_download), \
                mock.patch.object(gp, "pdf_pages", lambda path: 8):
            return gp.obtain(query)  # the fake download is not a real PDF; pdf_pages stands in for validation

    def test_acl_doi_gets_a_clean_folder_name(self):
        result = self._run("https://doi.org/10.18653/v1/N19-1423", {})
        self.assertTrue(result["ok"])
        self.assertEqual(result["pdf_path"], "papers/doi-10-18653-v1-n19-1423/doi-10-18653-v1-n19-1423.pdf")
        self.assertEqual(result["pages"], 8)
        # the same metadata is stored beside the PDF for find_assets.py
        stored = json.loads((self.root / "papers/doi-10-18653-v1-n19-1423/paper.json").read_text())
        self.assertEqual(stored["pdf_path"], result["pdf_path"])

    def test_paywalled_doi_falls_back_to_the_arxiv_copy(self):
        # The publisher answers with a challenge page (202), so the title comes from Crossref.
        result = self._run("https://doi.org/10.1109/CVPR.2016.90", {})
        self.assertTrue(result["ok"])
        self.assertEqual(result["arxiv_id"], "1512.03385")
        self.assertEqual(result["title"], "Deep Residual Learning for Image Recognition")
        self.assertEqual(self.downloaded[-1], "https://arxiv.org/pdf/1512.03385v1")
        # named by the bare arXiv id, like a paper downloaded from an arXiv link
        self.assertEqual(result["pdf_path"], "papers/1512.03385/1512.03385.pdf")

    def test_versioned_link_keeps_its_own_folder(self):
        result = self._run("https://arxiv.org/abs/1512.03385v1", {})
        self.assertEqual(result["pdf_path"], "papers/1512.03385v1/1512.03385v1.pdf")
        self.assertEqual(result["arxiv_version"], "v1")

    def test_pdf_too_large_for_the_budget_asks_for_a_background_run(self):
        def too_large(url, dest, **_):
            self.downloaded.append(url)
            raise gp.TooLarge(f"{url} is 40.8 MB; only 9 min remain in the time budget")

        def fake_fetch(url, timeout=None, **_):
            return 200, ATOM_RESNET.encode(), url

        with mock.patch.object(gp, "fetch", fake_fetch), mock.patch.object(gp, "download", too_large):
            result = gp.obtain("https://arxiv.org/abs/1512.03385")
        self.assertFalse(result["ok"])
        self.assertIn("time budget", result["reason"])
        self.assertIn("--timeout", result["hint"])
        self.assertEqual(len(self.downloaded), 1)  # the other addresses serve the same file

    def test_title_falls_back_to_openalex_when_not_on_arxiv(self):
        pages = {"https://api.openalex.org/works?search=Some%20Obscure%20Report&per_page=5": (
            200, json.dumps({"results": [
                {"title": "Unrelated", "locations": [{"pdf_url": "https://evil/unrelated.pdf"}]},
                {"title": "Some Obscure Report", "doi": "https://doi.org/10.1000/xyz",
                 "locations": [{"pdf_url": "https://oa/obscure.pdf"}], "open_access": {}},
            ]}).encode(), "")}

        def fake_fetch(url, timeout=None, **_):
            if "export.arxiv.org" in url:
                return 200, b"<feed></feed>", url
            return pages.get(url, (404, b"", url))

        def fake_download(url, dest, **_):
            self.downloaded.append(url)
            pathlib.Path(dest).write_bytes(PDF_BYTES[:5000])
            return {"bytes": 5000, "connections": 1, "seconds": 0.1}

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", fake_download), \
                mock.patch.object(gp, "pdf_pages", lambda path: 3):
            result = gp.obtain("Some Obscure Report")
        self.assertTrue(result["ok"])
        self.assertEqual(self.downloaded, ["https://oa/obscure.pdf"])
        self.assertEqual(result["doi"], "10.1000/xyz")
        self.assertEqual(result["pdf_path"], "papers/doi-10-1000-xyz/doi-10-1000-xyz.pdf")

    def test_paper_and_its_metadata_are_reused_without_network(self):
        folder = self.root / "papers" / "2401.03407"
        folder.mkdir(parents=True)
        (folder / "2401.03407.pdf").write_bytes(PDF_BYTES[:5000])
        (folder / "paper.json").write_text(json.dumps({"ok": True, "pdf_path": "papers/2401.03407/2401.03407.pdf",
                                                       "title": "Bilateral Reference"}))
        with mock.patch.object(gp, "fetch", side_effect=AssertionError("must not touch the network")), \
                mock.patch.object(gp, "download", side_effect=AssertionError("must not download")), \
                mock.patch.object(gp, "pdf_pages", lambda path: 8):
            result = gp.obtain("https://arxiv.org/abs/2401.03407")
        self.assertTrue(result["reused"])
        self.assertEqual(result["pdf_path"], "papers/2401.03407/2401.03407.pdf")
        self.assertEqual(result["title"], "Bilateral Reference")

    def test_existing_pdf_without_metadata_is_not_downloaded_again(self):
        folder = self.root / "papers" / "2401.03407"
        folder.mkdir(parents=True)
        (folder / "2401.03407.pdf").write_bytes(PDF_BYTES[:5000])

        def fake_fetch(url, timeout=None, **_):
            return 200, ATOM_RESNET.encode(), url

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", side_effect=AssertionError("must not download")), \
                mock.patch.object(gp, "pdf_pages", lambda path: 8):
            result = gp.obtain("https://arxiv.org/abs/2401.03407")
        self.assertTrue(result["ok"])
        self.assertTrue(result["reused"])
        self.assertEqual(result["title"], "Deep Residual Learning for Image Recognition")
        stored = json.loads((folder / "paper.json").read_text())
        self.assertEqual(stored["pdf_path"], "papers/2401.03407/2401.03407.pdf")

    def test_unparseable_download_is_reported_and_not_kept(self):
        def fake_fetch(url, timeout=None, **_):
            return 200, ATOM_RESNET.encode(), url

        def fake_download(url, dest, **_):
            pathlib.Path(dest).write_bytes(b"%PDF-1.4\nbroken")
            return {"bytes": 15, "connections": 1, "seconds": 0.1}

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", fake_download), \
                mock.patch.object(gp, "pdf_pages", lambda path: 0):
            result = gp.obtain("https://arxiv.org/abs/2010.11929")
        self.assertFalse(result["ok"])
        self.assertIn("PDF", result["reason"])
        self.assertFalse((self.root / "papers" / "2010.11929" / "2010.11929.pdf").exists())

    def test_nothing_downloadable_reports_every_attempt(self):
        def fake_fetch(url, timeout=None, **_):
            return 403, b"forbidden", url

        def failing_download(url, dest, **_):
            raise gp.DownloadError(f"HTTP Error 403: Forbidden")

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", failing_download):
            result = gp.obtain("https://openreview.net/forum?id=abc")
        self.assertFalse(result["ok"])
        self.assertTrue(any(t["url"].endswith("pdf?id=abc") for t in result["tried"]))
        self.assertEqual(list((self.root / "papers").glob("*")), [])

    def test_site_behind_a_browser_check_reports_why_and_what_to_do(self):
        # OpenReview answers the PDF request with 403 and shows a browser-check page instead of the paper.
        def fake_fetch(url, timeout=None, **_):
            return 200, b"<html><head><title>Verifying your browser | OpenReview</title></head><body></body></html>", url

        def failing_download(url, dest, **_):
            raise gp.DownloadError(f"{url}: <HTTPError 403: 'Forbidden'>")

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", failing_download):
            result = gp.obtain("https://openreview.net/forum?id=nZeVKeeFYf9")
        self.assertFalse(result["ok"])
        self.assertFalse(result.get("title"))  # the browser-check page's title is not the paper's
        self.assertIn("OpenReview", result["hint"])
        self.assertIn("403", " ".join(t["error"] for t in result["tried"]))
        self.assertNotIn("hint", self._run("https://arxiv.org/abs/1512.03385", {}))

    def test_link_on_a_blocked_site_is_resolved_through_openalex(self):
        # OpenReview shows a browser-check page, but OpenAlex knows which work lives at that address.
        atom_lora = ATOM_RESNET.replace("1512.03385", "2106.09685").replace(
            "Deep Residual Learning for Image Recognition", "LoRA: Low-Rank Adaptation of Large Language Models")

        def fake_fetch(url, timeout=None, **_):
            if "api.openalex.org" in url:
                self.assertIn("locations.landing_page_url", url)
                body = {"results": [{"title": "LoRA: Low-Rank Adaptation of Large Language Models",
                                     "ids": {"arxiv": "https://arxiv.org/abs/2106.09685"}}]}
                return 200, json.dumps(body).encode(), url
            if "export.arxiv.org" in url:
                return 200, atom_lora.encode(), url
            return 200, b"<html><head><title>Verifying your browser | OpenReview</title></head></html>", url

        def fake_download(url, dest, **_):
            self.downloaded.append(url)
            if "openreview.net" in url:
                raise gp.DownloadError("HTTP Error 403: Forbidden")
            pathlib.Path(dest).write_bytes(PDF_BYTES[:5000])
            return {"bytes": 5000, "connections": 1, "seconds": 0.1}

        with mock.patch.object(gp, "fetch", fake_fetch), \
                mock.patch.object(gp, "download", fake_download), \
                mock.patch.object(gp, "pdf_pages", lambda path: 8):
            result = gp.obtain("https://openreview.net/forum?id=nZeVKeeFYf9")
        self.assertTrue(result["ok"])
        self.assertEqual(result["arxiv_id"], "2106.09685")
        self.assertEqual(result["title"], "LoRA: Low-Rank Adaptation of Large Language Models")
        self.assertEqual(self.downloaded[0], "https://openreview.net/pdf?id=nZeVKeeFYf9")
        self.assertEqual(self.downloaded[-1], "https://arxiv.org/pdf/2106.09685")
        self.assertNotIn("hint", result)

    def test_unregistered_doi_says_so(self):
        # Crossref answers 404 both for a mistyped DOI and for one it does not index; the registry tells them apart.
        def run(handle_code):
            def fake_fetch(url, timeout=None, **_):
                if "api/handles/" in url:
                    return 200, json.dumps({"responseCode": handle_code}).encode(), url
                return 404, b"", url

            with mock.patch.object(gp, "fetch", fake_fetch), \
                    mock.patch.object(gp, "download", side_effect=AssertionError("nothing to download")):
                return gp.obtain("https://doi.org/10.1145/3292500.0000000")

        self.assertIn("not registered", run(100)["hint"])  # 100: Handle Not Found
        self.assertNotIn("hint", run(1))


if __name__ == "__main__":
    unittest.main()
