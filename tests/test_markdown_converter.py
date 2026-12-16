from __future__ import annotations

import unittest

from scraper.markdown_converter import convert_html_to_markdown
from scraper.models import Article, build_article_slug, render_article_document


class MarkdownConverterTests(unittest.TestCase):
    def test_removes_nav_ads_and_noise_without_dropping_partial_class_matches(self) -> None:
        raw_html = (
            "<header><nav><a href='/'>Home</a></nav></header>"
            "<div role='navigation'><a href='/docs'>Docs</a></div>"
            "<div class='ad-banner'>Buy now</div>"
            "<div id='cookie-consent'>Accept cookies</div>"
            "<aside class='sidebar'>Related links</aside>"
            "<script>alert('x')</script>"
            "<style>.x { color: red; }</style>"
            "<p style='display: none'>Hidden text</p>"
            "<div aria-hidden='true'>Ignored</div>"
            "<!-- comment -->"
            "<main>"
            "<div class='rich-content-viewer_headerTwo__3f-vr'>"
            "<h2>Setup Guide</h2>"
            "<p>Connect your screen.</p>"
            "</div>"
            "</main>"
            "<footer>Copyright 2026</footer>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(markdown, "## Setup Guide\n\nConnect your screen.\n")

    def test_preserves_relative_links_and_strips_unsafe_links_and_base64_images(self) -> None:
        raw_html = (
            "<ul>"
            "<li><a href='#WhatYoullNeed'>What You'll Need</a></li>"
            "<li><a href='/hc/en-us/articles/360051014713'>YouTube Guide</a></li>"
            "<li><a href='//example.com/docs'>Protocol Relative</a></li>"
            "<li><a href='javascript:void(0)'>Plain Label</a></li>"
            "</ul>"
            "<p><a name='WhatYoullNeed'></a></p>"
            "<p><img src='data:image/png;base64,AAAA' alt='Blob'></p>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "- [What You'll Need](#WhatYoullNeed)\n"
            "- [YouTube Guide](/hc/en-us/articles/360051014713)\n"
            "- [Protocol Relative](https://example.com/docs)\n"
            "- Plain Label\n",
        )

    def test_preserves_fenced_code_blocks_and_inline_code(self) -> None:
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

    def test_converts_nested_lists_and_indented_blocks_inside_list_items(self) -> None:
        raw_html = (
            "<ul>"
            "<li>Parent item"
            "<ul><li>Child one</li><li>Child two</li></ul>"
            "</li>"
            "</ul>"
            "<ol start='2'>"
            "<li><p>Send payload:</p><pre><code class='language-json'>{\"ok\": true}</code></pre></li>"
            "<li>Verify response.</li>"
            "</ol>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "- Parent item\n"
            "  - Child one\n"
            "  - Child two\n\n"
            "2. Send payload:\n\n"
            "   ```json\n"
            '   {"ok": true}\n'
            "   ```\n"
            "3. Verify response.\n"
        )
        self.assertEqual(markdown, expected)

    def test_converts_callout_tables_to_blockquotes_and_multi_column_tables_to_gfm(self) -> None:
        raw_html = (
            "<figure class='wysiwyg-table'><table><tbody>"
            "<tr><td><p><strong>NOTE</strong></p></td></tr>"
            "<tr><td>Files in Trash count toward storage.</td></tr>"
            "</tbody></table></figure>"
            "<table>"
            "<thead><tr><th>Plan</th><th>Limit</th><th>Notes</th></tr></thead>"
            "<tbody><tr><td>Pro | Plus</td><td>100</td></tr></tbody>"
            "</table>"
        )

        markdown = convert_html_to_markdown(raw_html)

        expected = (
            "> **NOTE**\n"
            ">\n"
            "> Files in Trash count toward storage.\n\n"
            "| Plan | Limit | Notes |\n"
            "| --- | --- | --- |\n"
            "| Pro \\| Plus | 100 |  |\n"
        )
        self.assertEqual(markdown, expected)

    def test_normalizes_wysiwyg_emphasis_quirks(self) -> None:
        raw_html = (
            "<p><span class='wysiwyg-underline'><strong>Instruction 2</strong></span>"
            "<strong>:</strong> Select <strong>Save </strong>and click "
            "<strong>P</strong><strong>review</strong></p>"
            "<p><strong>*</strong> Applies to Free plan only.</p>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "**Instruction 2:** Select **Save** and click **Preview**\n\n"
            "**\\*** Applies to Free plan only.\n",
        )

    def test_renders_article_document_with_url_metadata_and_safe_slug(self) -> None:
        slug = build_article_slug(
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            article_id=360051014713,
            title="How to Use YouTube with OptiSigns",
        )
        fallback_slug = build_article_slug(
            html_url="",
            article_id=42,
            title="How to Set Up: Split-View?!",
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
        self.assertEqual(fallback_slug, "42-how-to-set-up-split-view")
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
