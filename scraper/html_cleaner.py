from __future__ import annotations

import re

from bs4 import BeautifulSoup, Comment, Tag


NOISE_TAGS = frozenset(
    {
        "aside",
        "button",
        "footer",
        "form",
        "header",
        "input",
        "nav",
        "noscript",
        "script",
        "select",
        "style",
        "svg",
        "textarea",
    }
)

NOISE_ROLES = frozenset(
    {
        "alertdialog",
        "banner",
        "complementary",
        "contentinfo",
        "dialog",
        "navigation",
        "search",
    }
)

HEURISTIC_NOISE_CONTAINERS = frozenset({"div", "figure", "section", "span"})

NOISE_IDENTIFIER_PATTERN = re.compile(
    r"(?:^|[-_])("
    r"ad|ads|advert|advertisement|breadcrumb|breadcrumbs|consent|cookie|"
    r"footer|header|modal|nav|navbar|navigation|newsletter|popup|"
    r"promo|promotion|share|sidebar|social|sponsored"
    r")(?:$|[-_])",
    re.IGNORECASE,
)

HIDDEN_STYLE_PATTERN = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden)",
    re.IGNORECASE,
)


EMPHASIS_TAG_GROUPS = {
    "strong": "strong",
    "b": "strong",
    "em": "em",
    "i": "em",
}


def parse_and_clean_html(raw_html: str) -> BeautifulSoup:
    soup = BeautifulSoup(raw_html, "html.parser")
    remove_html_comments(soup)
    remove_noise_elements(soup)
    remove_empty_anchors(soup)
    unwrap_presentational_spans(soup)
    merge_adjacent_emphasis_tags(soup)
    return soup


def remove_html_comments(soup: BeautifulSoup) -> None:
    for comment in soup.find_all(string=lambda node: isinstance(node, Comment)):
        comment.extract()


def remove_noise_elements(soup: BeautifulSoup) -> None:
    for tag in list(soup.find_all(True)):
        if tag.decomposed or tag.attrs is None:
            continue
        if is_noise_element(tag):
            tag.decompose()


def remove_empty_anchors(soup: BeautifulSoup) -> None:
    for anchor in list(soup.find_all("a")):
        if anchor.decomposed or anchor.attrs is None:
            continue
        href = (anchor.get("href") or "").strip()
        has_visible_content = bool(anchor.get_text(strip=True)) or bool(
            anchor.find(["img", "video", "iframe"])
        )
        if not href and not has_visible_content:
            anchor.decompose()


def unwrap_presentational_spans(soup: BeautifulSoup) -> None:
    for span in list(soup.find_all("span")):
        if span.decomposed or span.attrs is None:
            continue
        span.unwrap()


def merge_adjacent_emphasis_tags(soup: BeautifulSoup) -> None:
    for tag in list(soup.find_all(list(EMPHASIS_TAG_GROUPS))):
        if tag.decomposed or tag.attrs is None or tag.parent is None:
            continue
        current_group = EMPHASIS_TAG_GROUPS.get((tag.name or "").lower())
        while True:
            sibling = tag.next_sibling
            if not isinstance(sibling, Tag):
                break
            sibling_group = EMPHASIS_TAG_GROUPS.get((sibling.name or "").lower())
            if sibling_group != current_group:
                break
            for child in list(sibling.contents):
                tag.append(child.extract())
            sibling.decompose()


def is_noise_element(tag: Tag) -> bool:
    tag_name = (tag.name or "").lower()
    if tag_name in NOISE_TAGS:
        return True
    if is_hidden_element(tag):
        return True
    role = (tag.get("role") or "").strip().lower()
    if role in NOISE_ROLES:
        return True
    if tag_name in HEURISTIC_NOISE_CONTAINERS and has_noise_identifier(tag):
        return True
    return False


def is_hidden_element(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    aria_hidden = (tag.get("aria-hidden") or "").strip().lower()
    if aria_hidden == "true":
        return True
    inline_style = tag.get("style") or ""
    return bool(HIDDEN_STYLE_PATTERN.search(inline_style))


def has_noise_identifier(tag: Tag) -> bool:
    identifiers: list[str] = []
    element_id = tag.get("id")
    if isinstance(element_id, str) and element_id.strip():
        identifiers.append(element_id.strip())
    class_names = tag.get("class")
    if isinstance(class_names, list):
        identifiers.extend(str(name) for name in class_names if name)
    elif isinstance(class_names, str) and class_names.strip():
        identifiers.extend(class_names.split())
    return any(NOISE_IDENTIFIER_PATTERN.search(token) for token in identifiers)
