"""Tests for find_assets.py and the shared helpers. Run: python3 -m unittest discover -s tests -v"""
import contextlib
import http.server
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import find_assets as fa  # noqa: E402
import paper_common as pc  # noqa: E402

README_BIREFNET = """---
license: mit
---
# BiRefNet (CAAI AIR'24) \U0001f680

[Paper arXiv:2401.03407](https://arxiv.org/abs/2401.03407) official code.
Checkpoints: https://drive.google.com/drive/folders/1s2Xe and https://huggingface.co/ZhengPeng7/BiRefNet
"""

MS_SEARCH = {
    "Code": 200,
    "Data": {"Model": {"TotalCount": 4, "Models": [
        {"Path": "Comfy-Org", "Name": "BiRefNet", "Downloads": 11740, "Stars": 10, "License": "other",
         "LastUpdatedTime": 1793212550, "RelatedArxivId": []},
        {"Path": "modelscope", "Name": "BiRefNet", "Downloads": 23987, "Stars": 29, "License": "mit",
         "LastUpdatedTime": 1770300189, "RelatedArxivId": ["2401.03407"]},
        {"Path": "modelscope", "Name": "BiRefNet", "Downloads": 23987, "Stars": 29, "License": "mit",
         "LastUpdatedTime": 1770300189, "RelatedArxivId": ["2401.03407"]},
    ]}},
}

HF_SEARCH = [{"id": "Comfy-Org/BiRefNet", "downloads": 408673, "likes": 73, "tags": []},
             {"id": "ZhengPeng7/BiRefNet", "downloads": 766616, "likes": 693, "tags": ["arxiv:2401.03407"]}]
HF_BY_ARXIV = [{"id": "ZhengPeng7/BiRefNet", "downloads": 766616, "likes": 693, "tags": ["arxiv:2401.03407"]}]

GH_SEARCH = {"total_count": 2, "items": [
    {"full_name": "ZhengPeng7/BiRefNet", "html_url": "https://github.com/ZhengPeng7/BiRefNet",
     "stargazers_count": 4501, "pushed_at": "2026-12-05T23:21:00Z", "archived": False,
     "description": "[CAAI AIR'24] Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
     "license": {"spdx_id": "MIT"}},
    {"full_name": "viperyl/ComfyUI-BiRefNet", "html_url": "https://github.com/viperyl/ComfyUI-BiRefNet",
     "stargazers_count": 315, "pushed_at": "2024-08-17T16:38:15Z", "archived": False,
     "description": None, "license": None},
]}
GH_CITED_ONLY = {"total_count": 1, "items": [
    {"full_name": "ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO", "html_url": "https://github.com/ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO",
     "stargazers_count": 413, "pushed_at": "2024-07-30T23:24:24Z", "archived": False,
     "description": "ComfyUI node", "license": {"spdx_id": "GPL-3.0"}},
]}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/huggingface.co"):
            self.close_connection = True  # stand-in for the blocked host: never answer
            return
        path, _, query = self.path.partition("?")
        trimmed = "&".join(p for p in query.split("&") if not p.startswith(("limit=", "full=")))
        status, body = next((self.server.pages[key] for key in (self.path, f"{path}?{trimmed}", path)
                             if key in self.server.pages), (404, b"not found"))
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_PUT = do_GET

    def log_message(self, *args):
        pass


class FakeWeb:
    """Answers /modelscope, /huggingface.co, /hf-mirror, /github and /raw paths from a dict."""

    def __init__(self, pages):
        self.pages = pages
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.pages = pages
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self):
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class HelpersTests(unittest.TestCase):
    def test_asset_links_strips_sentence_punctuation_and_dedupes(self):
        text = ("Code: https://github.com/a/b. Weights (see https://huggingface.co/a/b) "
                "and https://github.com/a/b again, plus https://modelscope.cn/models/a/b.")
        self.assertEqual(pc.asset_links(text),
                         ["https://github.com/a/b", "https://huggingface.co/a/b",
                          "https://modelscope.cn/models/a/b"])

    def test_clean_url_removes_stray_brackets(self):
        self.assertEqual(pc.clean_url("https://huggingface.co/deepseek-ai/DeepSeek-R1-Zero{}"),
                         "https://huggingface.co/deepseek-ai/DeepSeek-R1-Zero")
        self.assertEqual(pc.clean_url("https://github.com/a/b)."), "https://github.com/a/b")
        self.assertEqual(pc.clean_url("https://en.wikipedia.org/wiki/Foo_(bar)"), "https://en.wikipedia.org/wiki/Foo_(bar)")

    def test_asset_links_ignores_ordinary_urls(self):
        self.assertEqual(pc.asset_links("https://arxiv.org/abs/2401.03407 https://example.org/x"), [])

    def test_join_wrapped_urls(self):
        text = ("available at https://github.com/\ngoogle-research/vision_transformer\n"
                "See our site https://example.org/paper\nWe propose a new method here.\n"
                "Weights: https://drive.google.com/drive/folders/1s2Xe0cj-\n2ctnJBR24563yMSCOu4CcxM")
        self.assertEqual(fa.join_wrapped(text).splitlines(),
                         ["available at https://github.com/google-research/vision_transformer",
                          "See our site https://example.org/paper",
                          "We propose a new method here.",
                          "Weights: https://drive.google.com/drive/folders/1s2Xe0cj-2ctnJBR24563yMSCOu4CcxM"])

    def test_readme_cites_paper_by_arxiv_id_doi_or_title(self):
        title = "Bilateral Reference for High-Resolution Dichotomous Image Segmentation"
        self.assertTrue(fa.readme_cites(README_BIREFNET, ["2401.03407"], None, title))
        self.assertTrue(fa.readme_cites("Read our paper: arXiv 2401.03407", ["2401.03407"], None, title))
        self.assertTrue(fa.readme_cites("Paper: https://doi.org/10.26599/AIR.2024.9150038", [], "10.26599/AIR.2024.9150038", title))
        self.assertTrue(fa.readme_cites("Implementation of Bilateral Reference for High-Resolution Dichotomous Image Segmentation.", [], None, title))
        self.assertFalse(fa.readme_cites(README_BIREFNET, ["2501.12948"], None, "DeepSeek-R1: Incentivizing Reasoning"))
        self.assertFalse(fa.readme_cites("", ["2401.03407"], None, title))

    def test_readme_weight_hints(self):
        hints = fa.weight_hints(README_BIREFNET)
        self.assertIn("https://drive.google.com/drive/folders/1s2Xe", hints)
        self.assertIn("https://huggingface.co/ZhengPeng7/BiRefNet", hints)

    def test_hub_organisation_pages_are_recognised(self):
        self.assertEqual(fa.hub_org("https://huggingface.co/Qwen"), ("huggingface", "Qwen"))
        self.assertEqual(fa.hub_org("https://www.modelscope.cn/organization/qwen"), ("modelscope", "qwen"))
        self.assertIsNone(fa.hub_org("https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"))
        self.assertIsNone(fa.hub_org("https://huggingface.co/docs/transformers"))
        self.assertIsNone(fa.hub_org("https://huggingface.co/datasets/Qwen"))

    def test_readme_weight_hints_skip_images_and_hub_front_pages(self):
        readme = ("![](https://huggingface.co/timm/resnet50/resolve/main/card.png) "
                  "Models: https://huggingface.co/timm https://huggingface.co/timm/resnet50 "
                  "https://github.com/qubvel/classification_models/releases/download/0.0.1/resnet50.h5")
        self.assertEqual(fa.weight_hints(readme), [
            "https://huggingface.co/timm/resnet50",
            "https://github.com/qubvel/classification_models/releases/download/0.0.1/resnet50.h5"])


SELF_REFERENCE_WINDOWS = [  # the paper presents the linked work as its own
    "these mod- els yield modest accuracies of a few percentage points below ResNets of comparable size. "
    "This seemingly discouraging outcome may be expected: Transformers lack some of the inductive biases "
    "Fine-tuning code and pre-trained models are available at https://github.com/",
    "Our codes are publicly available at",
    "We release DeepSeek-R1 series models to the public at",
    "have released the fundamental model inference code (",
]
THIRD_PARTY_WINDOWS = [  # the paper links someone else's work
    "our implementation, similar to the open-source implementation, is very slow on TPUs. Therefore, we were "
    "not able to use it for extensive large-scale experiments. These may be",
    "An open reproduction of deepseek-r1, January 2025. URL",
    "provided as a ComfyUI node, which helps a lot in matting foreground segmentation 2",
    "",
]


class SelfReferenceTests(unittest.TestCase):
    def test_paper_wording_that_presents_a_link_as_the_authors_own(self):
        for window in SELF_REFERENCE_WINDOWS:
            with self.subTest(window=window[:50]):
                self.assertTrue(fa.self_reference(window))
        for window in THIRD_PARTY_WINDOWS:
            with self.subTest(window=window[:50]):
                self.assertFalse(fa.self_reference(window))

    def test_readme_that_declares_itself_the_official_implementation(self):
        title = "Bilateral Reference for High-Resolution Dichotomous Image Segmentation"
        official = "# BiRefNet\n[Paper arXiv:2401.03407](https://arxiv.org/abs/2401.03407) | Official PyTorch implementation."
        self.assertTrue(fa.readme_declares_official(official, ["2401.03407"], None, title))
        self.assertTrue(fa.readme_declares_official("Official implementation of " + title, [], None, title))
        unofficial = "Unofficial PyTorch re-implementation. Read the paper: arXiv:2401.03407."
        self.assertFalse(fa.readme_declares_official(unofficial, ["2401.03407"], None, title))
        elsewhere = "Official implementation of Some Other Method. " + "lorem ipsum " * 40 + "Built on ViT arXiv:2010.11929."
        self.assertFalse(fa.readme_declares_official(elsewhere, ["2010.11929"], None, "An Image is Worth 16x16 Words"))
        self.assertFalse(fa.readme_declares_official("", ["2401.03407"], None, title))


class MetaTests(unittest.TestCase):
    def test_paper_metadata_written_by_get_paper_is_understood(self):
        meta = {"ok": True, "pdf_path": "papers/2401.03407/2401.03407.pdf", "title": "Bilateral Reference",
                "arxiv_id": "2401.03407", "arxiv_version": "v7", "doi": "10.26599/AIR.2024.9150038",
                "code_links": ["https://github.com/ZhengPeng7/BiRefNet"], "abstract": "x", "comment": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "paper.json"
            path.write_text(json.dumps(meta))
            loaded = fa.load_meta(str(path))
        self.assertEqual(loaded["arxiv_ids"], ["2401.03407"])
        self.assertEqual(loaded["title"], "Bilateral Reference")
        self.assertEqual(loaded["doi"], "10.26599/AIR.2024.9150038")
        self.assertEqual(loaded["author_links"], ["https://github.com/ZhengPeng7/BiRefNet"])
        self.assertEqual(loaded["pdf_path"], "papers/2401.03407/2401.03407.pdf")

    def test_meta_without_useful_fields_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "paper.json"
            path.write_text(json.dumps({"ok": False, "reason": "paywalled"}))
            loaded = fa.load_meta(str(path))
        self.assertEqual(loaded, {"arxiv_ids": [], "title": "", "doi": None, "author_links": [], "pdf_path": None,
                                 "authors": []})


class PdfFallbackTests(unittest.TestCase):
    def test_corrupt_pdf_falls_back_to_pdftotext(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(pathlib.Path(tmp) / "broken.pdf")
            pathlib.Path(path).write_bytes(b"%PDF-1.5\nnot really a pdf")
            text = "Code is available at https://github.com/\nsome-owner/some-repo\n"
            completed = mock.Mock(stdout=text)
            with mock.patch.object(fa.subprocess, "run", return_value=completed) as run:
                links = fa.pdf_links(path)
            self.assertEqual(run.call_args.args[0], ["pdftotext", path, "-"])
        self.assertEqual(links, ["https://github.com/some-owner/some-repo"])


class RelationTests(unittest.TestCase):
    """How a candidate relates to the paper: author, mirror, third party, or unknown."""

    @staticmethod
    def item(repo, host="github", **flags):
        return {"repo": repo, "host": host, "cited": False, "cites": False, "paper_match": False,
                "linked_from": None, "self_reference": False, "official_readme": False,
                "verified": False, "downloads": 1, **flags}

    def test_relations(self):
        items = [
            self.item("ZhengPeng7/BiRefNet", "github", cited=True, cites=True, self_reference=True),
            self.item("ZhengPeng7/BiRefNet_HR", "huggingface", cites=True, verified=True),   # same owner
            self.item("ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO", cited=True),          # the paper mentions it, nothing more
            self.item("viperyl/ComfyUI-BiRefNet", cites=True, verified=True),   # someone else's integration
            self.item("modelscope/BiRefNet", "modelscope", cites=True, verified=True),          # platform re-upload
            self.item("AI-ModelScope/ZhengPeng7-BiRefNet", "modelscope", paper_match=True),     # platform re-upload
            self.item("Comfy-Org/BiRefNet", "huggingface"),                      # no evidence either way
        ]
        fa.classify(items, ["ZhengPeng7/BiRefNet"], (), ["BiRefNet"])
        self.assertEqual([i["relation"] for i in items],
                         ["author", "author", "third_party", "third_party", "mirror", "mirror", "unknown"])
        self.assertEqual(items[4]["upstream"], "ZhengPeng7/BiRefNet")
        self.assertEqual(items[5]["upstream"], "ZhengPeng7/BiRefNet")

    def test_a_repository_the_paper_links_and_that_cites_it_back_is_not_automatically_the_authors(self):
        # A third-party tool can be linked by the paper and cite the paper in turn.
        items = [self.item("csrhddlam/axial-deeplab", "github", cited=True, cites=True, verified=True)]
        fa.classify(items, ["google-research/vision_transformer"])
        self.assertEqual(items[0]["relation"], "third_party")

    def test_an_unchecked_namesake_on_modelscope_is_not_called_an_author_release(self):
        items = [self.item("google/vit-base-patch16-224", "huggingface", cites=True, verified=True),
                 self.item("google/vit-base-patch16-224", "modelscope", paper_match=True)]
        fa.classify(items, ["google-research/vision_transformer"], (), ["ViT"])
        self.assertEqual(items[0]["relation"], "author")
        self.assertEqual((items[1]["relation"], items[1]["upstream"]), ("namesake", "google/vit-base-patch16-224"))

    def test_owner_names_that_differ_only_by_a_suffix_are_the_same_owner(self):
        items = [self.item("facebook/sam-vit-huge", "huggingface", cites=True, verified=True)]
        fa.classify(items, ["facebookresearch/segment-anything"], (), ["SAM"])
        self.assertEqual(items[0]["relation"], "author")

    def test_anchors_are_specific_to_a_hub(self):
        # the authors' repository on Hugging Face does not make its ModelScope namesake theirs
        items = [self.item("deepseek-ai/DeepSeek-R1", "huggingface", cited=True, self_reference=True),
                 self.item("deepseek-ai/DeepSeek-R1", "modelscope", paper_match=True)]
        fa.classify(items, {("huggingface", "deepseek-ai/DeepSeek-R1")})
        self.assertEqual([i["relation"] for i in items], ["author", "namesake"])

    def test_owner_named_like_an_author_is_pointed_out(self):
        # The paper of 2015 links no repository and its README does not say "official"; the owner's name is the clue.
        authors = ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun", "Zheng Peng"]

        def flag(repo, **evidence):
            return fa.author_name_match(RelationTests.item(repo, **evidence), authors)

        self.assertTrue(flag("KaimingHe/deep-residual-networks", cites=True))
        self.assertTrue(flag("xiangyu-zhang/resnet", paper_match=True))
        self.assertTrue(flag("ZhengPeng7/BiRefNet", cites=True))  # account names often end in digits
        # found by searching the paper's title words, although the README of 2015 cites nothing
        self.assertTrue(fa.author_name_match(
            RelationTests.item("KaimingHe/deep-residual-networks"), authors, ["deep residual"]))
        self.assertFalse(fa.author_name_match(
            RelationTests.item("KaimingHe/deep-residual-networks"), authors, ["ResNet"]))
        self.assertFalse(flag("KaimingHe/some-other-project", cites=False))  # not about this paper
        self.assertFalse(flag("timm/resnet50", cites=True))  # nobody on the paper is called timm
        self.assertFalse(flag("jian/some-repo", cites=True))  # too short a name to tell people apart

    def test_repositories_under_an_organisation_the_paper_names_are_the_authors(self):
        # The first page of the Qwen2.5-VL report links https://huggingface.co/Qwen and
        # https://modelscope.cn/organization/qwen instead of listing every model.
        items = [self.item("Qwen/Qwen2.5-VL-7B-Instruct", "huggingface"),
                 self.item("Qwen/Qwen2.5-VL-7B-Instruct-AWQ", "modelscope"),
                 self.item("Qwen/Qwen2.5-VL-7B-Instruct", "modelscope"),
                 self.item("Qwen/Qwen3-VL-8B-Instruct", "huggingface"),
                 self.item("someone-else/Qwen2.5-VL-7B-Instruct", "huggingface"),
                 # the model cards of the organisation's later models cite this paper too
                 self.item("Qwen/Qwen3-VL-8B-Instruct", "huggingface", cites=True, paper_match=True, verified=True)]
        fa.classify(items, {("github", "qwenlm/qwen3-vl")}, {("huggingface", "qwen"), ("modelscope", "qwen")},
                    ["Qwen2.5-VL"])
        self.assertEqual([i["relation"] for i in items],
                         ["author", "author", "author", "unknown", "unknown", "third_party"])

    def test_a_model_the_authors_readme_links_is_theirs_only_when_it_is_about_this_paper(self):
        # QwenLM/Qwen2.5-VL now redirects to QwenLM/Qwen3-VL, whose README links the Qwen3-VL models.
        items = [self.item("QwenLM/Qwen3-VL", cited=True, self_reference=True),
                 self.item("Qwen/Qwen3-VL-8B-Instruct", "huggingface", linked_from="author_readme"),
                 self.item("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "huggingface",
                           linked_from="author_readme", cites=True)]
        fa.classify(items, {("github", "qwenlm/qwen3-vl")})
        self.assertEqual([i["relation"] for i in items], ["author", "unknown", "author"])

    def test_order_and_summary(self):
        items = [self.item("Comfy-Org/BiRefNet", "huggingface", downloads=9),
                 self.item("viperyl/x", "github", cites=True, verified=True, downloads=8),
                 self.item("ZhengPeng7/BiRefNet", "github", cited=True, cites=True, downloads=1),
                 self.item("modelscope/BiRefNet", "modelscope", cites=True, verified=True, downloads=5)]
        fa.classify(items, ["ZhengPeng7/BiRefNet"])
        ranked = fa.rank(items)
        self.assertEqual([i["repo"] for i in ranked],
                         ["ZhengPeng7/BiRefNet", "modelscope/BiRefNet", "viperyl/x", "Comfy-Org/BiRefNet"])
        self.assertEqual(fa.relation_counts(ranked), {"author": 1, "namesake": 0, "mirror": 1, "third_party": 1, "unknown": 1})


class PdfLinkTests(unittest.TestCase):
    def test_pdf_links_combines_annotations_and_wrapped_text(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 100), "Code is available at https://github.com/")
            page.insert_text((72, 112), "google-research/vision_transformer")
            page.insert_textbox(fitz.Rect(72, 130, 400, 160), "see the project page")
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 130, 200, 150),
                              "uri": "https://huggingface.co/google/vit-base-patch16-224"})
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 160, 200, 180),
                              "uri": "https://arxiv.org/abs/2010.11929"})
            doc.save(path)
            doc.close()
            self.assertEqual(fa.pdf_links(str(path)),
                             ["https://github.com/google-research/vision_transformer",
                              "https://huggingface.co/google/vit-base-patch16-224"])

    def test_links_in_the_title_block_and_footnotes_of_the_first_page_are_the_authors_own(self):
        # The Qwen2.5-VL report prints its GitHub repository above the abstract, without any wording
        # such as "our code is available at". A link in the body of a page proves nothing.
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.pdf"
            doc = fitz.open()
            page = doc.new_page()
            for top, uri in ((40, "https://github.com/QwenLM/Qwen2.5-VL"),
                             (400, "https://github.com/someone-else/tool-in-the-intro"),
                             (800, "https://github.com/the-authors/footnote-repo")):
                page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, top, 300, top + 12), "uri": uri})
            second = doc.new_page()
            second.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 40, 300, 52),
                                "uri": "https://github.com/someone-else/on-page-two"})
            doc.save(path)
            doc.close()
            _, _, own = fa._scan_pdf(str(path))
        self.assertEqual(own, {"https://github.com/QwenLM/Qwen2.5-VL",
                               "https://github.com/the-authors/footnote-repo"})


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.web = FakeWeb({
            "/modelscope/search": (200, json.dumps(MS_SEARCH).encode()),
            "/modelscope/empty": (200, b'{"Code":200,"Data":{"Model":{"Models":[]}}}'),
            "/modelscope/detail/modelscope/BiRefNet": (404, b"never fetched by the search"),
            "/modelscope/detail/modelscope/BiRefNet/repo": (200, README_BIREFNET.encode()),
            "/hf-mirror/api/models?search=BiRefNet&sort=downloads&direction=-1": (200, json.dumps(HF_SEARCH).encode()),
            "/hf-mirror/api/models?filter=arxiv:2401.03407": (200, json.dumps(HF_BY_ARXIV).encode()),
            "/hf-mirror/ZhengPeng7/BiRefNet/raw/main/README.md": (200, README_BIREFNET.encode()),
            "/github/search": (200, json.dumps(GH_SEARCH).encode()),
            "/github/repos/ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO": (200, json.dumps(GH_CITED_ONLY["items"][0]).encode()),
            "/github/ratelimited": (403, b'{"message": "API rate limit exceeded"}'),
            "/raw/ZhengPeng7/BiRefNet/HEAD/README.md": (200, README_BIREFNET.encode()),
            "/raw/viperyl/ComfyUI-BiRefNet/HEAD/README.md": (200, b"# Unrelated\nJust a ComfyUI node.\n"),
        })

    def tearDown(self):
        self.web.close()

    def _urls(self, **overrides):
        urls = dict(MODELSCOPE_SEARCH=self.web.base + "/modelscope/search",
                    HF_API=self.web.base + "/huggingface.co/api",
                    HF_MIRROR_API=self.web.base + "/hf-mirror/api",
                    GITHUB_SEARCH=self.web.base + "/github/search",
                    GITHUB_API=self.web.base + "/github",
                    GITHUB_RAW=self.web.base + "/raw")
        urls.update(overrides)
        return urls

    def test_modelscope_results_are_deduped_sorted_and_tagged_with_the_paper(self):
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.search_modelscope("BiRefNet", ["2401.03407"], limit=5)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([item["repo"] for item in result["items"]], ["modelscope/BiRefNet", "Comfy-Org/BiRefNet"])
        top = result["items"][0]
        self.assertEqual(top["url"], "https://www.modelscope.cn/models/modelscope/BiRefNet")
        self.assertEqual(top["downloads"], 23987)
        self.assertTrue(top["paper_match"])
        self.assertFalse(result["items"][1]["paper_match"])
        self.assertEqual(result["items"][1]["updated"], "2026-10-28")

    def test_modelscope_mirror_of_a_cited_github_repo_is_looked_up_directly(self):
        pages = {"/modelscope/detail/ZhengPeng7/BiRefNet": (
            200, json.dumps({"Code": 200, "Data": {"Path": "ZhengPeng7", "Name": "BiRefNet", "Downloads": 5,
                                                   "Stars": 1, "License": "mit", "LastUpdatedTime": 1770000000,
                                                   "RelatedArxivId": []}}).encode()),
            "/modelscope/detail/modelscope/BiRefNet": (200, b'{"Code":10010205001,"Message":"record not found"}')}
        for path, page in pages.items():
            self.web.pages[path] = page
        urls = self._urls(MODELSCOPE_DETAIL=self.web.base + "/modelscope/detail",
                          MODELSCOPE_SEARCH=self.web.base + "/modelscope/empty")
        with mock.patch.multiple(fa, **urls), mock.patch.object(fa.time, "sleep"):
            result = fa.search_modelscope("nothing-matches-xyz", ["2401.03407"], limit=5,
                                          cited=["https://github.com/ZhengPeng7/BiRefNet",
                                                 "https://github.com/modelscope/BiRefNet"])
        self.assertEqual([item["repo"] for item in result["items"]], ["ZhengPeng7/BiRefNet"])
        self.assertTrue(result["items"][0]["cited"])
        self.assertEqual(result["not_found"], ["modelscope/BiRefNet"])
        self.assertIsNone(result["error"])

    def test_huggingface_falls_back_to_the_mirror_and_merges_the_arxiv_filter(self):
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.search_huggingface("BiRefNet", ["2401.03407"], limit=5)
        self.assertEqual(result["status"], "mirror")
        self.assertEqual([item["repo"] for item in result["items"]], ["ZhengPeng7/BiRefNet", "Comfy-Org/BiRefNet"])
        top = result["items"][0]
        self.assertEqual(top["url"], "https://huggingface.co/ZhengPeng7/BiRefNet")
        self.assertEqual(top["mirror_url"], "https://hf-mirror.com/ZhengPeng7/BiRefNet")
        self.assertTrue(top["paper_match"])

    def test_github_results_and_rate_limit_reporting(self):
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.search_github("BiRefNet", limit=5)
            limited = fa.search_github("BiRefNet", limit=5, _search_url=self.web.base + "/github/ratelimited")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["items"][0]["repo"], "ZhengPeng7/BiRefNet")
        self.assertEqual(result["items"][0]["stars"], 4501)
        self.assertEqual(result["items"][0]["license"], "MIT")
        self.assertEqual(limited["status"], "error")
        self.assertIn("rate limit", limited["error"])

    def test_github_search_retries_once_after_a_rate_limit(self):
        real_fetch, calls = fa.fetch, []

        def flaky_fetch(url, **kwargs):
            calls.append(url)
            if len(calls) == 1:
                return 403, b'{"message": "API rate limit exceeded"}', url
            return real_fetch(url, **kwargs)

        with mock.patch.object(fa, "fetch", flaky_fetch), mock.patch.object(fa.time, "sleep"):
            result = fa.search_github("BiRefNet", limit=5, _search_url=self.web.base + "/github/search")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(calls), 2)

    def test_candidates_are_verified_and_related_to_the_paper(self):
        self.web.pages["/github/cited"] = (200, json.dumps(GH_CITED_ONLY).encode())
        self.web.pages["/raw/ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO/HEAD/README.md"] = (200, b"# Node\nA ComfyUI node.\n")
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"],
                             title="Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
                             cited=["https://github.com/ZhengPeng7/BiRefNet",
                                    "https://github.com/ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO"], limit=5)
        by_repo = {item["repo"]: item for item in result["github"]["items"] + result["github"].get("cited_only", [])}
        author = by_repo["ZhengPeng7/BiRefNet"]
        self.assertTrue(author["cited"])
        self.assertIn("https://drive.google.com/drive/folders/1s2Xe", author["weight_links"])
        self.assertEqual(by_repo["ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO"]["relation"], "third_party")
        self.assertTrue(by_repo["ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO"]["cited"])
        self.assertEqual(by_repo["viperyl/ComfyUI-BiRefNet"]["relation"], "unknown")  # README unrelated to the paper

        self.assertEqual(result["huggingface"]["items"][0]["relation"], "author")
        mirror, third_party = result["modelscope"]["items"][0], result["modelscope"]["items"][1]
        self.assertEqual((mirror["repo"], mirror["relation"]), ("modelscope/BiRefNet", "mirror"))
        self.assertEqual(mirror["upstream"], "ZhengPeng7/BiRefNet")
        self.assertEqual(third_party["relation"], "unknown")
        self.assertEqual(result["summary"]["github"], {"author": 1, "namesake": 0, "mirror": 0, "third_party": 1, "unknown": 1})

    def test_hub_repos_linked_from_the_paper_or_the_author_readme_are_added(self):
        readme = README_BIREFNET + "\nHR weights: https://huggingface.co/ZhengPeng7/BiRefNet_HR\n"
        self.web.pages["/raw/ZhengPeng7/BiRefNet/HEAD/README.md"] = (200, readme.encode())
        self.web.pages["/hf-mirror/api/models/ZhengPeng7/BiRefNet_HR"] = (
            200, json.dumps({"id": "ZhengPeng7/BiRefNet_HR", "downloads": 50304, "likes": 86,
                             "tags": ["arxiv:2401.03407"], "lastModified": "2026-02-04T22:43:55.000Z"}).encode())
        self.web.pages["/hf-mirror/ZhengPeng7/BiRefNet_HR/raw/main/README.md"] = (200, README_BIREFNET.encode())
        self.web.pages["/hf-mirror/api/models/ZhengPeng7/BiRefNet-portrait"] = (
            200, json.dumps({"id": "ZhengPeng7/BiRefNet-portrait", "downloads": 43473, "likes": 19, "tags": []}).encode())
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"],
                             title="Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
                             cited=["https://github.com/ZhengPeng7/BiRefNet",
                                    "https://huggingface.co/ZhengPeng7/BiRefNet-portrait/tree/main"], limit=1)
        items = {item["repo"]: item for item in result["huggingface"]["items"]}
        # limit=1 keeps the portrait repo out of the name search; it is still listed because the paper links it
        self.assertEqual(result["huggingface"]["items"][0]["repo"], "ZhengPeng7/BiRefNet")
        self.assertEqual(items["ZhengPeng7/BiRefNet-portrait"]["linked_from"], "paper")
        self.assertEqual(items["ZhengPeng7/BiRefNet-portrait"]["relation"], "author")
        self.assertEqual(items["ZhengPeng7/BiRefNet_HR"]["linked_from"], "author_readme")
        self.assertEqual(items["ZhengPeng7/BiRefNet_HR"]["relation"], "author")
        self.assertEqual(items["ZhengPeng7/BiRefNet_HR"]["updated"], "2026-02-04")

    def test_hub_links_that_are_not_model_repos_are_ignored(self):
        self.assertIsNone(fa.hub_repo("https://huggingface.co/docs/transformers/index"))
        self.assertIsNone(fa.hub_repo("https://huggingface.co/spaces/ZhengPeng7/demo"))
        self.assertIsNone(fa.hub_repo("https://github.com/ZhengPeng7/BiRefNet"))
        self.assertEqual(fa.hub_repo("https://huggingface.co/ZhengPeng7/BiRefNet/resolve/main/model.safetensors"),
                         ("huggingface", "ZhengPeng7/BiRefNet"))
        self.assertEqual(fa.hub_repo("https://www.modelscope.cn/models/modelscope/BiRefNet/files"),
                         ("modelscope", "modelscope/BiRefNet"))

    def test_author_links_from_the_paper_decide_what_is_official(self):
        citing = "# A ComfyUI node\nBased on the paper arXiv:2401.03407.\n"
        self.web.pages["/raw/viperyl/ComfyUI-BiRefNet/HEAD/README.md"] = (200, citing.encode())
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"],
                             title="Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
                             cited=["https://github.com/ZhengPeng7/BiRefNet",
                                    "https://github.com/viperyl/ComfyUI-BiRefNet"],
                             author_links=["https://github.com/ZhengPeng7/BiRefNet"], limit=5)
        by_repo = {item["repo"]: item for item in result["github"]["items"]}
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "author")
        self.assertTrue(by_repo["ZhengPeng7/BiRefNet"]["self_reference"])
        # linked by the paper and citing it back, but the paper never presents it as its own
        self.assertEqual(by_repo["viperyl/ComfyUI-BiRefNet"]["relation"], "third_party")

    def test_top_search_results_are_checked_however_many_repos_come_from_the_paper(self):
        from_the_paper = [f"https://github.com/someone{i}/repo{i}" for i in range(6)]  # all pushed in first
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], limit=5, verify=True,
                             cited=from_the_paper + ["https://github.com/ZhengPeng7/BiRefNet"],
                             author_links=["https://github.com/ZhengPeng7/BiRefNet"])
        by_repo = {item["repo"]: item for item in result["github"]["items"]}
        self.assertTrue(by_repo["ZhengPeng7/BiRefNet"]["verified"])
        self.assertIn("https://drive.google.com/drive/folders/1s2Xe", by_repo["ZhengPeng7/BiRefNet"]["weight_links"])
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "author")

    def test_a_repository_name_cut_at_a_line_break_is_not_added(self):
        # "https://github.com/meta-llama/llama-m" + "odels/..." reads as a repository that does not exist
        self.web.pages["/github/repos/meta-llama/llama-m"] = (404, b'{"message": "Not Found"}')
        self.web.pages["/github/repos/ZhengPeng7/BiRefNet"] = (
            200, json.dumps({"full_name": "ZhengPeng7/BiRefNet", "html_url": "https://github.com/ZhengPeng7/BiRefNet",
                             "stargazers_count": 4501, "pushed_at": "2026-12-05T23:21:00Z", "archived": False,
                             "description": "official", "license": {"spdx_id": "MIT"}}).encode())
        self.web.pages["/github/search"] = (200, json.dumps({"total_count": 0, "items": []}).encode())
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], limit=5, verify=False,
                             cited=["https://github.com/meta-llama/llama-m", "https://github.com/ZhengPeng7/BiRefNet"],
                             author_links=["https://github.com/ZhengPeng7/BiRefNet"])
        repos = [item["repo"] for item in result["github"]["items"]]
        self.assertEqual(repos, ["ZhengPeng7/BiRefNet"])
        self.assertEqual(result["github"]["items"][0]["stars"], 4501)

    def test_repositories_of_the_authors_organisation_are_checked_even_below_the_top_results(self):
        self.web.pages["/hf-mirror/api/models?search=BiRefNet&sort=downloads&direction=-1"] = (
            200, json.dumps(HF_SEARCH + [{"id": "ZhengPeng7/BiRefNet_lite", "downloads": 900, "likes": 3, "tags": []}]).encode())
        self.web.pages["/hf-mirror/ZhengPeng7/BiRefNet_lite/raw/main/README.md"] = (200, README_BIREFNET.encode())
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"), \
                mock.patch.object(fa, "VERIFY_TOP", 1):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], limit=5,
                             title="Bilateral Reference for High-Resolution Dichotomous Image Segmentation",
                             cited=["https://github.com/ZhengPeng7/BiRefNet"], verify=True)
        lite = next(i for i in result["huggingface"]["items"] if i["repo"] == "ZhengPeng7/BiRefNet_lite")
        self.assertTrue(lite["verified"])
        self.assertEqual(lite["relation"], "author")
        comf = next(i for i in result["huggingface"]["items"] if i["repo"] == "Comfy-Org/BiRefNet")
        self.assertFalse(comf["verified"])  # unrelated organisations are not chased

    def test_find_reports_which_hosts_answered(self):
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], cited=[], limit=3, verify=False)
        self.assertEqual([result[h]["status"] for h in ("modelscope", "huggingface", "github")],
                         ["ok", "mirror", "ok"])
        self.assertEqual(result["paper_links"], {"github": [], "huggingface": [], "modelscope": [], "other": []})

    def test_find_points_out_repositories_named_after_an_author(self):
        # The paper links nothing and both READMEs only cite the paper, so the owner's name is the clue.
        citing = (200, b"# BiRefNet\nAn implementation of arXiv:2401.03407\n")
        self.web.pages["/raw/ZhengPeng7/BiRefNet/HEAD/README.md"] = citing
        self.web.pages["/hf-mirror/ZhengPeng7/BiRefNet/raw/main/README.md"] = citing
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], cited=[], limit=3,
                             authors=["Zheng Peng"])
        by_repo = {item["repo"]: item for item in result["github"]["items"]}
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "third_party")
        self.assertTrue(by_repo["ZhengPeng7/BiRefNet"].get("author_name_match"))
        self.assertNotIn("author_name_match", by_repo["viperyl/ComfyUI-BiRefNet"])

    def _scan(self, links, contexts=None, front=()):
        # what _scan_pdf reports for a PDF: its links, the text around each, and the links on the first pages
        return mock.patch.object(fa, "_scan_pdf", return_value=(list(links), contexts or {}, set(front)))

    def test_models_under_an_organisation_named_on_the_first_page_are_the_authors(self):
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"), \
                self._scan(["https://huggingface.co/ZhengPeng7"], front=["https://huggingface.co/ZhengPeng7"]):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], cited=[], limit=3,
                             pdf="papers/x/x.pdf", verify=False)
        by_repo = {item["repo"]: item for item in result["huggingface"]["items"]}
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "author")
        self.assertNotEqual(by_repo["Comfy-Org/BiRefNet"]["relation"], "author")

    def test_an_organisation_page_the_paper_only_refers_to_is_not_the_authors(self):
        context = {"https://huggingface.co/ZhengPeng7": "we compare our node with the node from"}
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"), \
                self._scan(["https://huggingface.co/ZhengPeng7"], context):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], cited=[], limit=3,
                             pdf="papers/x/x.pdf", verify=False)
        by_repo = {item["repo"]: item for item in result["huggingface"]["items"]}
        self.assertNotEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "author")

    def test_a_repository_linked_in_the_title_block_is_the_authors_whether_or_not_its_readme_loads(self):
        own = {"https://github.com/ZhengPeng7/BiRefNet"}
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"), \
                self._scan(["https://github.com/ZhengPeng7/BiRefNet"], front=own), \
                mock.patch.object(fa, "_readme", return_value=""):  # the README request fails in this run
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"], cited=[], limit=3,
                             pdf="papers/x/x.pdf", verify=True)
        by_repo = {item["repo"]: item for item in result["github"]["items"]}
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["relation"], "author")
        self.assertFalse(by_repo["ZhengPeng7/BiRefNet"]["verified"])  # and the output says the README was not read

    def test_a_readme_request_that_fails_on_the_network_is_tried_once_more(self):
        calls = []

        def flaky_fetch(url, timeout=None, **_):
            calls.append(url)
            return ("ERR", b"timed out", url) if len(calls) == 1 else (200, b"# readme", url)

        with mock.patch.object(fa, "fetch", flaky_fetch), mock.patch.object(fa.time, "sleep"):
            text = fa._readme("github", {"repo": "a/b"}, "", None)
        self.assertEqual((text, len(calls)), ("# readme", 2))
        item = RelationTests.item("a/b")
        with mock.patch.object(fa, "_readme", return_value=""):
            fa._verify([("github", item)], "", (), None, "", [], time.monotonic() + 10, None)
        self.assertFalse(item["verified"])

    def test_results_that_carry_the_searched_name_come_before_the_rest(self):
        # Hugging Face also returns repositories tagged with the paper's arXiv id; better downloaded
        # later models must not push the paper's own models past the limit.
        def part(*repos):
            return {"status": "ok", "error": None,
                    "items": [{"repo": repo, "downloads": downloads, "stars": None} for repo, downloads in repos]}

        merged = fa._merge([part(("Qwen/Qwen3-VL-8B-Instruct", 90), ("Qwen/Qwen2.5-VL-72B-Instruct", 50)),
                            part(("Qwen/Qwen3-VL-4B-Instruct", 80), ("Qwen/Qwen2.5-VL-7B-Instruct", 40))],
                           3, ("ok",), ["Qwen2.5-VL"])
        self.assertEqual([item["repo"] for item in merged["items"]],
                         ["Qwen/Qwen2.5-VL-72B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"])

    def test_searches_keep_more_candidates_than_the_limit_so_that_the_merge_can_choose(self):
        # On Hugging Face, Qwen2.5-VL-72B-Instruct is the 26th result for its own name, after dozens of
        # third-party quantisations; cutting each search at the limit would never reach it.
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            github = fa.search_github("BiRefNet", limit=1)
            modelscope = fa.search_modelscope("BiRefNet", ["2401.03407"], limit=1)
            huggingface = fa.search_huggingface("BiRefNet", ["2401.03407"], limit=1)
        self.assertEqual(len(github["items"]), 2)
        self.assertEqual(len(modelscope["items"]), 2)
        self.assertEqual(len(huggingface["items"]), 2)  # the two distinct repositories of the fake
        preferred = fa._merge([part for part in [huggingface]], 1, ("ok", "mirror"), ["BiRefNet"],
                              preferred={"zhengpeng7"})
        self.assertEqual(preferred["items"][0]["repo"], "ZhengPeng7/BiRefNet")

    def test_models_tagged_with_the_paper_do_not_push_the_papers_own_models_out_of_the_search(self):
        def fake_fetch_json(url, timeout=None, **_):
            if "filter=arxiv" in url:  # later models of the same organisation carry the paper's arXiv id too
                return [{"id": f"Qwen/Qwen3-VL-{n}B-Instruct", "downloads": 10 ** 6 - n, "likes": 0, "tags": []}
                        for n in range(1, 8)]
            return [{"id": "Qwen/Qwen2.5-VL-7B-Instruct", "downloads": 500, "likes": 0, "tags": []},
                    {"id": "Qwen/Qwen2.5-VL-72B-Instruct", "downloads": 50, "likes": 0, "tags": []}]

        with mock.patch.object(fa, "fetch_json", fake_fetch_json), mock.patch.object(fa.time, "sleep"), \
                mock.patch.object(fa, "_hf_base", return_value=("https://hub/api", "mirror")):
            found = fa.search_huggingface("Qwen2.5-VL", ["2502.13923"], limit=1)
        self.assertEqual([item["repo"] for item in found["items"]][:2],
                         ["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"])

    def test_command_line_works_without_a_metadata_file(self):
        # a paper whose download failed, or a local PDF: only --pdf / --arxiv / --title are known
        out = io.StringIO()
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"), \
                mock.patch.object(fa, "_scan_pdf", return_value=([], {}, set())), contextlib.redirect_stdout(out):
            code = fa.main(["--name", "BiRefNet", "--arxiv", "2401.03407", "--pdf", "papers/x/x.pdf",
                            "--limit", "3", "--no-verify"])
        self.assertEqual(code, 0)
        result = json.loads(out.getvalue())
        self.assertEqual([result[h]["status"] for h in ("modelscope", "huggingface", "github")],
                         ["ok", "mirror", "ok"])

    def test_a_renamed_repository_is_reported_under_the_name_the_paper_uses(self):
        # QwenLM/Qwen2.5-VL redirects to QwenLM/Qwen3-VL; the reader needs to know which address the paper gave.
        pages = dict(self.web.pages)
        pages["/github/repos/ZhengPeng7/old-name"] = (
            200, json.dumps({"full_name": "ZhengPeng7/BiRefNet", "html_url": "https://github.com/ZhengPeng7/BiRefNet",
                             "stargazers_count": 4501, "pushed_at": "2026-12-05T23:21:00Z", "archived": False,
                             "description": "BiRefNet", "license": None}).encode())
        self.web.pages.clear()
        self.web.pages.update(pages)
        with mock.patch.multiple(fa, **self._urls()), mock.patch.object(fa.time, "sleep"):
            result = fa.find(names=["BiRefNet"], arxiv_ids=["2401.03407"],
                             cited=["https://github.com/ZhengPeng7/old-name"], limit=3, verify=False)
        by_repo = {item["repo"]: item for item in result["github"]["items"]}
        self.assertEqual(by_repo["ZhengPeng7/BiRefNet"]["cited_as"], "ZhengPeng7/old-name")
        self.assertTrue(by_repo["ZhengPeng7/BiRefNet"]["cited"])
        self.assertNotIn("cited_as", by_repo["viperyl/ComfyUI-BiRefNet"])


class BriefOutputTests(unittest.TestCase):
    def test_output_keeps_what_a_report_needs(self):
        def item(**extra):
            return {"repo": "a/b", "url": "https://x/a/b", "host": "github", "downloads": None, "stars": 5,
                    "license": "MIT", "updated": "2026-01-01", "description": "d", "cited": False, "cites": True,
                    "paper_match": False, "linked_from": None, "self_reference": False, "official_readme": False,
                    "verified": True, "relation": "third_party", "weight_links": [f"https://w/{n}" for n in range(9)],
                    "archived": False, **extra}

        result = {"paper_links": {"github": [], "huggingface": [], "modelscope": [], "other": []},
                  "author_links": [], "relation_basis": "none", "summary": {"github": {"author": 0}},
                  "github": {"status": "ok", "error": None, "not_found": [], "items": [
                      item(),
                      item(repo="o/n", url="https://x/o/n", relation="namesake", upstream="p/q", verified=False,
                           weight_links=[], author_name_match=True, stars=0),
                  ]}}
        self.assertEqual(fa.brief(result)["github"]["items"], [
            {"repo": "a/b", "url": "https://x/a/b", "relation": "third_party", "stars": 5,
             "weight_links": [f"https://w/{n}" for n in range(6)]},
            {"repo": "o/n", "url": "https://x/o/n", "relation": "namesake", "weight_links": [],
             "upstream": "p/q", "verified": False, "author_name_match": True}])


if __name__ == "__main__":
    unittest.main()
