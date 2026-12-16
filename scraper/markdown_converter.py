from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from bs4 import NavigableString, PageElement, Tag

from scraper.html_cleaner import parse_and_clean_html


class SegmentKind(Enum):
    INLINE_RUN = "inline_run"
    BLOCK = "block"
    NESTED_LIST = "nested_list"


class InlineTokenKind(Enum):
    IMAGE = "image"
    TEXT = "text"


@dataclass(frozen=True)
class RenderedSegment:
    kind: SegmentKind
    content: str


@dataclass(frozen=True)
class InlineToken:
    kind: InlineTokenKind
    text: str


BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "blockquote",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "iframe",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "ul",
        "video",
    }
)

HEADING_LEVELS = {
    "h1": 2,
    "h2": 2,
    "h3": 3,
    "h4": 4,
    "h5": 5,
    "h6": 6,
}

IGNORED_CODE_LANGUAGES = frozenset({"auto", "none", "plain", "plaintext", "text"})
LANGUAGE_CLASS_PATTERN = re.compile(r"^(?:language|lang)-([a-z0-9_+#.-]+)$", re.IGNORECASE)
VIDEO_HOST_KEYWORDS = ("youtube", "youtu.be", "vimeo", "wistia", "loom")
HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")
COLLAPSIBLE_WHITESPACE = re.compile(r"[ \t\r\n]+")
EXCESS_BLANK_LINES = re.compile(r"\n{3,}")
BACKTICK_RUNS = re.compile(r"`+")


def convert_html_to_markdown(raw_html: str) -> str:
    soup = parse_and_clean_html(raw_html)
    root = soup.body if soup.body is not None else soup
    blocks = convert_children_to_blocks(root)
    combined = "\n\n".join(block for block in blocks if block)
    return normalize_markdown_document(combined)


def convert_children_to_blocks(container: Tag) -> list[str]:
    return [segment.content for segment in render_container_segments(container)]


def render_container_segments(container: Tag) -> list[RenderedSegment]:
    segments: list[RenderedSegment] = []
    pending_inline: list[PageElement] = []

    for child in container.children:
        if not isinstance(child, Tag):
            pending_inline.append(child)
            continue
        block_kind = classify_block_tag(child)
        if block_kind is None:
            pending_inline.append(child)
            continue

        inline_segment = flush_inline_nodes(pending_inline)
        if inline_segment is not None:
            segments.append(inline_segment)

        converted = convert_block_element(child)
        if converted:
            segments.append(RenderedSegment(kind=block_kind, content=converted))

    trailing_inline = flush_inline_nodes(pending_inline)
    if trailing_inline is not None:
        segments.append(trailing_inline)

    return segments


def classify_block_tag(tag: Tag) -> SegmentKind | None:
    tag_name = (tag.name or "").lower()
    if tag_name in ("ul", "ol"):
        return SegmentKind.NESTED_LIST
    if tag_name in BLOCK_TAGS:
        return SegmentKind.BLOCK
    return None


def flush_inline_nodes(pending_inline: list[PageElement]) -> RenderedSegment | None:
    if not pending_inline:
        return None
    rendered = render_inline_sequence(pending_inline).strip()
    pending_inline.clear()
    if not rendered:
        return None
    return RenderedSegment(kind=SegmentKind.INLINE_RUN, content=rendered)


def convert_block_element(tag: Tag) -> str:
    tag_name = (tag.name or "").lower()

    if tag_name in HEADING_LEVELS:
        return convert_heading(tag, HEADING_LEVELS[tag_name])
    if tag_name == "p":
        return render_inline_sequence(list(tag.children)).strip()
    if tag_name == "hr":
        return "---"
    if tag_name == "pre":
        return convert_code_block(tag)
    if tag_name == "blockquote":
        return convert_blockquote(tag)
    if tag_name in ("ul", "ol"):
        return convert_list(tag, ordered=(tag_name == "ol"))
    if tag_name == "table":
        return convert_table(tag)
    if tag_name == "iframe":
        return convert_iframe(tag)
    if tag_name == "video":
        return convert_video(tag)
    if tag_name == "figcaption":
        caption = render_inline_sequence(list(tag.children)).strip()
        return wrap_with_delimiters(caption, "*") if caption else ""
    if tag_name == "dt":
        term = render_inline_sequence(list(tag.children)).strip()
        return wrap_with_delimiters(term, "**") if term else ""

    nested_blocks = convert_children_to_blocks(tag)
    return "\n\n".join(block for block in nested_blocks if block)


def convert_heading(tag: Tag, level: int) -> str:
    heading_text = render_inline_sequence(
        list(tag.children),
        strip_emphasis=True,
    )
    normalized = COLLAPSIBLE_WHITESPACE.sub(" ", heading_text).strip()
    if not normalized:
        return ""
    return f"{'#' * level} {normalized}"


def convert_code_block(pre_tag: Tag) -> str:
    code_tag = pre_tag.find("code")
    source_tag = code_tag if isinstance(code_tag, Tag) else pre_tag
    language = extract_code_language(code_tag, pre_tag)
    raw_code = sanitize_unicode_characters(source_tag.get_text())
    normalized_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not normalized_code:
        return ""
    fence = choose_backtick_fence(normalized_code, minimum_length=3)
    return f"{fence}{language}\n{normalized_code}\n{fence}"


def extract_code_language(code_tag: Tag | None, pre_tag: Tag) -> str:
    for candidate in (code_tag, pre_tag):
        if candidate is None:
            continue
        classes = candidate.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        for class_name in classes:
            match = LANGUAGE_CLASS_PATTERN.match(str(class_name).strip())
            if match:
                language = match.group(1).lower()
                if language not in IGNORED_CODE_LANGUAGES:
                    return language
    return ""


def convert_blockquote(tag: Tag) -> str:
    inner_blocks = convert_children_to_blocks(tag)
    content = "\n\n".join(block for block in inner_blocks if block)
    return format_as_blockquote(content)


def format_as_blockquote(markdown_text: str) -> str:
    stripped = markdown_text.strip()
    if not stripped:
        return ""
    quoted_lines: list[str] = []
    for line in stripped.split("\n"):
        if line.strip():
            quoted_lines.append(f"> {line}")
        else:
            quoted_lines.append(">")
    return "\n".join(quoted_lines)


def convert_list(list_tag: Tag, ordered: bool) -> str:
    items = [
        child
        for child in list_tag.children
        if isinstance(child, Tag) and (child.name or "").lower() == "li"
    ]
    if not items:
        return ""

    start_index = parse_list_start(list_tag) if ordered else 1
    rendered_items: list[str] = []

    for offset, item in enumerate(items):
        marker = f"{start_index + offset}. " if ordered else "- "
        rendered_item = convert_list_item(item, marker)
        if rendered_item:
            rendered_items.append(rendered_item)

    return "\n".join(rendered_items)


def parse_list_start(list_tag: Tag) -> int:
    raw_start = list_tag.get("start")
    if raw_start is None:
        return 1
    try:
        return int(str(raw_start).strip())
    except ValueError:
        return 1


def convert_list_item(item: Tag, marker: str) -> str:
    segments = render_container_segments(item)
    if not segments:
        return ""

    indent = " " * len(marker)
    first_lines = segments[0].content.split("\n")
    output_parts = [
        marker + first_lines[0],
        *(indent + line if line else "" for line in first_lines[1:]),
    ]
    result = "\n".join(output_parts)

    for segment in segments[1:]:
        indented_block = indent_block(segment.content, indent)
        separator = "\n" if segment.kind is SegmentKind.NESTED_LIST else "\n\n"
        result = f"{result}{separator}{indented_block}"

    return result


def indent_block(text: str, indent: str) -> str:
    return "\n".join(f"{indent}{line}" if line else "" for line in text.split("\n"))


def convert_table(table_tag: Tag) -> str:
    rows = extract_direct_table_rows(table_tag)
    if not rows:
        return ""

    has_header_cells = any(
        cell.name == "th" for row in rows for cell in extract_row_cells(row)
    )
    max_columns = max((len(extract_row_cells(row)) for row in rows), default=0)
    if max_columns == 0:
        return ""

    if max_columns == 1 and not has_header_cells:
        return convert_callout_table(rows)

    return convert_data_table(rows, max_columns)


def extract_direct_table_rows(table_tag: Tag) -> list[Tag]:
    rows: list[Tag] = []
    for child in table_tag.children:
        if not isinstance(child, Tag):
            continue
        child_name = (child.name or "").lower()
        if child_name == "tr":
            rows.append(child)
        elif child_name in ("thead", "tbody", "tfoot"):
            for section_child in child.children:
                if isinstance(section_child, Tag) and (section_child.name or "").lower() == "tr":
                    rows.append(section_child)
    return rows


def extract_row_cells(row_tag: Tag) -> list[Tag]:
    return [
        child
        for child in row_tag.children
        if isinstance(child, Tag) and (child.name or "").lower() in ("th", "td")
    ]


def convert_callout_table(rows: list[Tag]) -> str:
    paragraphs: list[str] = []
    for row in rows:
        for cell in extract_row_cells(row):
            cell_blocks = convert_children_to_blocks(cell)
            cell_text = "\n\n".join(block for block in cell_blocks if block).strip()
            if cell_text:
                paragraphs.append(cell_text)
    return format_as_blockquote("\n\n".join(paragraphs))


def convert_data_table(rows: list[Tag], column_count: int) -> str:
    rendered_rows: list[list[str]] = []
    for row in rows:
        cells = [render_table_cell(cell) for cell in extract_row_cells(row)]
        padded_cells = cells + [""] * (column_count - len(cells))
        rendered_rows.append(padded_cells[:column_count])

    if not rendered_rows:
        return ""

    header_row = rendered_rows[0]
    separator_row = ["---"] * column_count
    body_rows = rendered_rows[1:]

    markdown_lines = [
        format_table_row(header_row),
        format_table_row(separator_row),
        *(format_table_row(row) for row in body_rows),
    ]
    return "\n".join(markdown_lines)


def render_table_cell(cell: Tag) -> str:
    blocks = convert_children_to_blocks(cell)
    joined = "<br>".join(block.replace("\n", "<br>") for block in blocks if block)
    collapsed = HORIZONTAL_WHITESPACE.sub(" ", joined).strip()
    return collapsed.replace("|", "\\|")


def format_table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def convert_iframe(tag: Tag) -> str:
    src = normalize_url(tag.get("src") or "")
    if not src:
        return ""
    title = normalize_inline_text(tag.get("title") or "")
    if not title:
        is_video = any(keyword in src.lower() for keyword in VIDEO_HOST_KEYWORDS)
        title = "Embedded Video" if is_video else "Embedded Content"
    return f"[{escape_link_label(title)}]({format_markdown_url(src)})"


def convert_video(tag: Tag) -> str:
    src = normalize_url(tag.get("src") or "")
    if not src:
        source_tag = tag.find("source")
        if isinstance(source_tag, Tag):
            src = normalize_url(source_tag.get("src") or "")
    if not src:
        return ""
    title = normalize_inline_text(tag.get("title") or "") or "Video"
    return f"[{escape_link_label(title)}]({format_markdown_url(src)})"


def render_inline_sequence(
    nodes: list[PageElement],
    strip_emphasis: bool = False,
) -> str:
    tokens: list[InlineToken] = []
    for node in nodes:
        rendered = render_inline_node(node, strip_emphasis=strip_emphasis)
        if not rendered:
            continue
        kind = (
            InlineTokenKind.IMAGE
            if isinstance(node, Tag) and (node.name or "").lower() == "img"
            else InlineTokenKind.TEXT
        )
        tokens.append(InlineToken(kind=kind, text=rendered))

    combined_chunks: list[str] = []
    previous_token: InlineToken | None = None
    for token in tokens:
        if previous_token is not None and needs_image_boundary_break(previous_token, token):
            combined_chunks.append("\n\n")
        combined_chunks.append(token.text)
        previous_token = token

    joined = "".join(combined_chunks)
    cleaned_lines = [
        HORIZONTAL_WHITESPACE.sub(" ", line) for line in joined.split("\n")
    ]
    return "\n".join(cleaned_lines)


def needs_image_boundary_break(
    previous: InlineToken,
    current: InlineToken,
) -> bool:
    match (previous.kind, current.kind):
        case (InlineTokenKind.IMAGE, InlineTokenKind.TEXT):
            return current.text[:1].isalnum()
        case (InlineTokenKind.TEXT, InlineTokenKind.IMAGE):
            return previous.text[-1:].isalnum()
        case _:
            return False


def render_inline_node(node: PageElement, strip_emphasis: bool = False) -> str:
    if isinstance(node, NavigableString):
        return normalize_text_node(str(node))

    if not isinstance(node, Tag):
        return ""

    tag_name = (node.name or "").lower()

    if tag_name == "br":
        return "\n"
    if tag_name == "code":
        return convert_inline_code(node)
    if tag_name == "img":
        return convert_image(node)
    if tag_name == "a":
        return convert_link(node, strip_emphasis=strip_emphasis)
    if tag_name == "iframe":
        return convert_iframe(node)
    if tag_name == "video":
        return convert_video(node)

    inner = render_inline_sequence(list(node.children), strip_emphasis=strip_emphasis)

    if strip_emphasis:
        return inner
    if tag_name in ("strong", "b"):
        return wrap_with_delimiters(inner, "**")
    if tag_name in ("em", "i"):
        return wrap_with_delimiters(inner, "*")
    if tag_name in ("del", "s", "strike"):
        return wrap_with_delimiters(inner, "~~")

    return inner


def convert_inline_code(tag: Tag) -> str:
    raw = sanitize_unicode_characters(tag.get_text())
    normalized = COLLAPSIBLE_WHITESPACE.sub(" ", raw).strip()
    if not normalized:
        return ""
    delimiter = choose_backtick_fence(normalized, minimum_length=1)
    if normalized.startswith("`") or normalized.endswith("`"):
        return f"{delimiter} {normalized} {delimiter}"
    return f"{delimiter}{normalized}{delimiter}"


def convert_image(tag: Tag) -> str:
    src = normalize_url(tag.get("src") or "")
    if not src or src.lower().startswith("data:"):
        return ""
    alt = escape_link_label(normalize_inline_text(tag.get("alt") or ""))
    return f"![{alt}]({format_markdown_url(src)})"


def convert_link(tag: Tag, strip_emphasis: bool = False) -> str:
    href = normalize_url(tag.get("href") or "")
    raw_label = render_inline_sequence(
        list(tag.children),
        strip_emphasis=strip_emphasis,
    )
    leading_space = " " if raw_label[:1].isspace() else ""
    trailing_space = " " if raw_label[-1:].isspace() else ""
    label = COLLAPSIBLE_WHITESPACE.sub(" ", raw_label).strip()

    if not href or href.lower().startswith("javascript:"):
        return f"{leading_space}{label}{trailing_space}" if label else ""

    formatted_href = format_markdown_url(href)
    if not label:
        if formatted_href.startswith(("http://", "https://")):
            return f"<{formatted_href}>"
        return ""

    return f"{leading_space}[{label}]({formatted_href}){trailing_space}"


def wrap_with_delimiters(text: str, delimiter: str) -> str:
    if not text.strip():
        return text
    leading_count = len(text) - len(text.lstrip(" \t"))
    trailing_count = len(text) - len(text.rstrip(" \t"))
    leading = text[:leading_count]
    trailing = text[len(text) - trailing_count :] if trailing_count else ""
    core = text[leading_count : len(text) - trailing_count if trailing_count else len(text)]

    if core.startswith(delimiter) and core.endswith(delimiter) and len(core) > len(delimiter) * 2:
        return f"{leading}{core}{trailing}"

    if "*" in delimiter and set(core) == {"*"}:
        escaped_asterisks = core.replace("*", "\\*")
        return f"{leading}{delimiter}{escaped_asterisks}{delimiter}{trailing}"

    if "\n" in core:
        wrapped_lines = [
            wrap_with_delimiters(line, delimiter) if line.strip() else line
            for line in core.split("\n")
        ]
        joined_lines = "\n".join(wrapped_lines)
        return f"{leading}{joined_lines}{trailing}"

    return f"{leading}{delimiter}{core}{delimiter}{trailing}"


def choose_backtick_fence(content: str, minimum_length: int) -> str:
    runs = BACKTICK_RUNS.findall(content)
    longest_run = max((len(run) for run in runs), default=0)
    return "`" * max(minimum_length, longest_run + 1)


def normalize_url(raw_url: str) -> str:
    cleaned = sanitize_unicode_characters(raw_url).strip()
    if cleaned.startswith("//"):
        return f"https:{cleaned}"
    return cleaned


def format_markdown_url(url: str) -> str:
    return url.replace(" ", "%20")


def escape_link_label(text: str) -> str:
    return text.replace("[", "\\[").replace("]", "\\]")


def sanitize_unicode_characters(text: str) -> str:
    return text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")


def normalize_text_node(text: str) -> str:
    cleaned = sanitize_unicode_characters(text)
    return COLLAPSIBLE_WHITESPACE.sub(" ", cleaned)


def normalize_inline_text(text: str) -> str:
    return normalize_text_node(text).strip()


def normalize_markdown_document(markdown: str) -> str:
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    collapsed = EXCESS_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
    return f"{collapsed}\n" if collapsed else ""
