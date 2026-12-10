# reading-papers

ZCode 的读论文技能（skill）。发来一篇论文，它会下载论文、在右侧 PDF 面板里标出重点并逐处讲解、查找配套的代码和模型权重，并把笔记保存到工作区。

## 功能

- **下载**：支持 arXiv 链接或编号、DOI、论文标题，以及 OpenReview、ACL Anthology 等链接。付费墙的期刊论文改用 arXiv 副本；OpenReview 需要浏览器验证时，通过 OpenAlex 找到同一篇论文的 arXiv 副本。
- **标出重点并讲解**：在 PDF 面板中标出痛点、方法设计、实验结果、结论四类重点。回复和笔记里，每处重点都给出原文，以及并排的“翻译｜解读”两栏。
- **追问**：对论文内容提问时，用论文原文回答，把依据标出来，并给出翻译和解读。论文里没有写的内容会如实说明。
- **代码与权重**：按 ModelScope、Hugging Face、GitHub 的顺序查找，每个仓库标明性质：作者官方、同名仓库、平台搬运、第三方或未确认。只报告接口实际返回的链接。
- **笔记**：`papers/<编号>/notes.md` 保存全部重点和资源链接，`highlights.json` 保存每处的引文和讲解。

## 环境要求

- ZCode 桌面版，并启用 PDF 面板插件。技能使用它提供的 `open_document`、`read_document`、`show_in_viewer` 等工具。
- Python 3.9 或更高版本。
- 可选：PyMuPDF（`pip install pymupdf`），用于读取 PDF 的页数和其中的链接。没有安装时，脚本改用 `pdftotext` 读取链接。

## 安装

把仓库克隆到 ZCode 的用户级技能目录：

```bash
git clone https://github.com/JiXin424/reading-papers.git ~/.zcode/skills/reading-papers
```

安装后不需要其他配置。读到论文相关的请求时，ZCode 会自动使用这个技能。

## 使用

直接发论文的链接、DOI、标题或 PDF 路径，例如：

- “帮我读一下这篇论文 <链接>，重点标出来并讲解。”
- “这篇论文的代码和权重在哪里？只要链接。”
- “第 3 处”：在面板里单独显示这一处重点，并给出完整的翻译和解读。
- “全部标出来”：在面板里重新显示全部重点。
- “这篇论文的损失函数由哪几个部分组成？”：追问，用论文原文回答并标出依据。

## 文件

| 文件 | 作用 |
|---|---|
| `SKILL.md` | 技能说明：读论文的流程和注意事项 |
| `scripts/get_paper.py` | 下载论文并保存元数据 |
| `scripts/find_assets.py` | 查找代码仓库和模型权重 |
| `scripts/paper_common.py` | 两个脚本共用的网络函数 |
| `tests/` | 两个脚本的单元测试 |

运行测试：

```bash
cd ~/.zcode/skills/reading-papers && python3 -m unittest discover -s tests
```

## 已知限制

- PDF 面板的一次调用只能附带一段 500 字以内的说明。全部重点共用这一段，按编号列出简要讲解；需要某一处的完整讲解时，单独显示那一处。
- 本机无法直接访问 huggingface.co 时，脚本自动改用 hf-mirror.com。
- GitHub 接口有访问频率限制，触发时脚本会报告结果不完整。
- 几十 MB 的 PDF 需要在后台下载，脚本会给出提示。
