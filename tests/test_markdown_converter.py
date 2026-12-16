from __future__ import annotations

import unittest

from scraper.markdown_converter import convert_html_to_markdown
from scraper.models import Article, build_article_slug, render_article_document


class MarkdownConverterTests(unittest.TestCase):
    def test_removes_navigation_ads_and_hidden_noise(self) -> None:
        raw_html = (
            "<header><nav><a href='/'>Home</a></nav></header>"
            "<div class='ad-banner'>Buy now</div>"
            "<div id='cookie-consent'>Accept cookies</div>"
            "<aside class='sidebar'>Related links</aside>"
            "<script>alert('x')</script>"
            "<style>.x { color: red; }</style>"
            "<p style='display: none'>Hidden text</p>"
            "<!-- internal html comment -->"
            "<main><h2>Setup Guide</h2><p>Connect your screen.</p></main>"
            "<footer>Copyright 2026</footer>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(markdown, "## Setup Guide\n\nConnect your screen.\n")

    def test_preserves_relative_and_anchor_links(self) -> None:
        raw_html = (
            "<ul>"
            "<li><a href='#WhatYoullNeed'>What You'll Need</a></li>"
            "<li><a href='/hc/en-us/articles/360051014713'>YouTube Guide</a></li>"
            "<li><a href='//example.com/docs'>Protocol Relative</a></li>"
            "</ul>"
            "<p><a name='WhatYoullNeed'></a></p>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "- [What You'll Need](#WhatYoullNeed)\n"
            "- [YouTube Guide](/hc/en-us/articles/360051014713)\n"
            "- [Protocol Relative](https://example.com/docs)\n",
        )

    def test_preserves_code_blocks_and_inline_code(self) -> None:
        raw_html = (
            "<p>Send an HTTP <code>POST</code> request with <code>`key`</code>:</p>"
            "<pre class='wysiwyg-code-block'><code class='language-json'>"
            '{\n  "status": "Ready"\n}\n'
            "</code></pre>"
            "<pre class='wysiwyg-code-block'><code class='language-auto'>"
            "curl -X POST https://example.com/hook\n"
            "</code></pre>"
            "<pre><code>```md\nnested fence\n```</code></pre>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "Send an HTTP `POST` request with `` `key` ``:\n\n"
            "```json\n"
            '{\n  "status": "Ready"\n}\n'
            "```\n\n"
            "```\n"
            "curl -X POST https://example.com/hook\n"
            "```\n\n"
            "````\n"
            "```md\n"
            "nested fence\n"
            "```\n"
            "````\n"
        )
        self.assertEqual(markdown, expected)

    def test_normalizes_headings_and_demotes_body_h1(self) -> None:
        raw_html = (
            "<h1><strong>Method 1\u00a0</strong></h1>"
            "<h2>Using <code>POST</code></h2>"
            "<h3><span>Step 1</span></h3>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "## Method 1\n\n## Using `POST`\n\n### Step 1\n",
        )

    def test_converts_nested_and_ordered_lists(self) -> None:
        raw_html = (
            "<ul>"
            "<li>Parent item"
            "<ul><li>Child one</li><li>Child two</li></ul>"
            "</li>"
            "</ul>"
            "<ol start='2'>"
            "<li><p>Second step.</p><p>Extra note.</p></li>"
            "<li>Third step.</li>"
            "</ol>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "- Parent item\n"
            "  - Child one\n"
            "  - Child two\n\n"
            "2. Second step.\n\n"
            "   Extra note.\n"
            "3. Third step.\n"
        )
        self.assertEqual(markdown, expected)

    def test_converts_single_column_callout_table_to_blockquote(self) -> None:
        raw_html = (
            "<figure class='wysiwyg-table'><table><tbody>"
            "<tr><td><p><strong>NOTE</strong></p></td></tr>"
            "<tr><td>Files in Trash count toward storage.</td></tr>"
            "</tbody></table></figure>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "> **NOTE**\n>\n> Files in Trash count toward storage.\n",
        )

    def test_converts_multi_column_table_to_gfm_table(self) -> None:
        raw_html = (
            "<table>"
            "<thead><tr><th>Plan</th><th>Limit</th></tr></thead>"
            "<tbody><tr><td>Pro | Plus</td><td>100</td></tr></tbody>"
            "</table>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "| Plan | Limit |\n"
            "| --- | --- |\n"
            "| Pro \\| Plus | 100 |\n"
        )
        self.assertEqual(markdown, expected)

    def test_moves_boundary_whitespace_outside_emphasis(self) -> None:
        raw_html = "<p>Select <strong>Save </strong>to continue.</p>"

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(markdown, "Select **Save** to continue.\n")

    def test_merges_adjacent_emphasis_tags(self) -> None:
        raw_html = (
            "<p><span class='wysiwyg-underline'><strong>Instruction 2</strong></span>"
            "<strong>:</strong> Click <strong>P</strong><strong>review</strong></p>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(markdown, "**Instruction 2:** Click **Preview**\n")

    def test_escapes_standalone_bold_asterisk(self) -> None:
        raw_html = "<p><strong>*</strong> Applies to Free plan only.</p>"

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(markdown, "**\\*** Applies to Free plan only.\n")

    def test_separates_inline_image_from_adjacent_text(self) -> None:
        raw_html = "<p><img src='https://example.com/a.png' alt='Preview'>Alternatively, use Split Screen.</p>"

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "![Preview](https://example.com/a.png)\n\nAlternatively, use Split Screen.\n",
        )

    def test_preserves_embedded_videos_as_markdown_links(self) -> None:
        raw_html = (
            "<iframe src='//www.youtube-nocookie.com/embed/GyWZd10ure0'></iframe>"
            "<video title='Walkthrough' src='https://support.optisigns.com/v.mp4'></video>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "[Embedded Video](https://www.youtube-nocookie.com/embed/GyWZd10ure0)\n\n"
            "[Walkthrough](https://support.optisigns.com/v.mp4)\n"
        )
        self.assertEqual(markdown, expected)

    def test_builds_slug_and_renders_article_document(self) -> None:
        slug = build_article_slug(
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            article_id=360051014713,
            title="How to Use YouTube with OptiSigns",
        )
        article = Article(
            article_id=360051014713,
            title="How to Use YouTube with OptiSigns",
            slug=slug,
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            updated_at="2026-12-11T18:06:45Z",
            body_html="<p>Play YouTube videos.</p>",
        )

        document = render_article_document(article, convert_html_to_markdown(article.body_html))

        self.assertEqual(slug, "360051014713-how-to-use-youtube-with-optisigns")
        self.assertEqual(
            document,
            "# How to Use YouTube with OptiSigns\n\n"
            "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns\n"
            "Last Updated: 2026-12-11T18:06:45Z\n\n"
            "---\n\n"
            "Play YouTube videos.\n",
        )


if __name__ == "__main__":
    unittest.main()
