"""Landmark elements, empty links, block links and heading line breaks.

Four shapes seen on real profile and listing pages, reduced to small
hand-written fixtures:

* a page ``<header>`` that holds the page's only ``<h1>`` is content, not
  site furniture; so are a ``<header>`` / ``<footer>`` that belong to an
  ``<article>``, ``<main>`` or ``<section>``;
* a link with no content never shows its own URL when it is hidden from
  the accessibility tree or only points into the same page, and uses its
  accessible name when it has one;
* a heading inside a link stays a heading;
* a heading is one line, whatever line breaks it contains.
"""

from __future__ import annotations

import pytest

from kaos_content import parse_markdown, serialize_markdown, serialize_text
from kaos_content.model.blocks import Block, BulletList, Heading, Paragraph
from kaos_content.model.document import ContentDocument
from kaos_content.model.inlines import LineBreak, Link
from kaos_content.parsers.html import parse_html
from kaos_content.shortcuts import heading, linebreak, paragraph, softbreak, text
from kaos_content.traversal.visitor import extract_text, walk

URL = "https://site.example/people/pat-example"


def doc(*blocks: Block) -> ContentDocument:
    return ContentDocument(body=blocks)


def md(html: str, url: str = URL) -> str:
    return serialize_markdown(parse_html(html, url=url)).strip()


def txt(html: str, url: str = URL) -> str:
    return serialize_text(parse_html(html, url=url)).strip()


# ---------------------------------------------------------------------------
# 1. <header> / <footer> are page chrome only at page level
# ---------------------------------------------------------------------------

PROFILE_PAGE = """
<html><body>
<header>
  <nav><a href="/">Home</a><a href="/people">People</a></nav>
  <h1 class="profile-name"><div>Pat  Example </div></h1>
  <p class="profile-title">Partner</p>
  <p class="profile-office">Springfield</p>
  <a href="tel:+15555550100">+1 555 555 0100</a>
  <a href="/vcard/pat-example.vcf">vCard</a>
</header>
<main><h2>Biography</h2><p>Pat advises clients.</p></main>
<footer><p>Copyright Example LLP</p></footer>
</body></html>
"""


class TestHeaderHoldingThePageHeading:
    def test_identity_block_is_kept(self) -> None:
        out = md(PROFILE_PAGE)
        assert out.startswith("# Pat Example\n")
        assert "Partner" in out
        assert "Springfield" in out
        assert "[+1 555 555 0100](tel:+15555550100)" in out
        assert "[vCard](https://site.example/vcard/pat-example.vcf)" in out
        assert "## Biography" in out

    def test_nav_inside_kept_header_is_still_skipped(self) -> None:
        out = md(PROFILE_PAGE)
        assert "Home" not in out
        assert "People" not in out

    def test_page_footer_is_still_skipped(self) -> None:
        assert "Copyright" not in md(PROFILE_PAGE)

    def test_site_banner_without_h1_is_skipped(self) -> None:
        html = (
            "<body><header><a href='/'>Example LLP</a><p>Tagline</p></header>"
            "<main><h1>Title</h1><p>Body.</p></main></body>"
        )
        assert md(html) == "# Title\n\nBody."

    def test_site_title_h1_is_skipped_when_content_has_its_own_h1(self) -> None:
        # Older templates put the site name in an <h1> in the banner.
        html = (
            "<body><header><h1><a href='/'>Example LLP</a></h1><p>Tagline</p></header>"
            "<div><h1>Article title</h1><p>Body.</p></div></body>"
        )
        assert md(html) == "# Article title\n\nBody."

    def test_banner_h1_is_kept_when_it_is_the_only_h1(self) -> None:
        html = "<body><header><h1>Annual report</h1></header><div><h2>Part 1</h2></div></body>"
        assert md(html) == "# Annual report\n\n## Part 1"

    def test_h1_inside_nav_does_not_make_a_header_content(self) -> None:
        html = (
            "<body><header><nav><h1>Menu</h1><a href='/a'>A</a></nav><p>Tagline</p></header>"
            "<p>Body.</p></body>"
        )
        assert md(html) == "Body."

    def test_empty_h1_does_not_make_a_header_content(self) -> None:
        html = "<body><header><h1> </h1><p>Tagline</p></header><p>Body.</p></body>"
        assert md(html) == "Body."

    def test_page_footer_holding_the_only_h1_is_kept(self) -> None:
        html = "<body><p>Body.</p><footer><h1>Colophon</h1><p>Set in type.</p></footer></body>"
        assert md(html) == "Body.\n\n# Colophon\n\nSet in type."


class TestHeaderAndFooterOfASection:
    @pytest.mark.parametrize("scope", ["article", "main", "section", "aside"])
    def test_header_of_sectioning_element_is_content(self, scope: str) -> None:
        html = (
            f"<body><{scope}><header><h2>Title</h2><p>By A. Writer</p></header>"
            f"<p>Body.</p></{scope}></body>"
        )
        assert md(html) == "## Title\n\nBy A. Writer\n\nBody."

    @pytest.mark.parametrize("scope", ["article", "main", "section"])
    def test_footer_of_sectioning_element_is_content(self, scope: str) -> None:
        html = (
            f"<body><{scope}><p>Body.</p><footer><p>Filed under Notes</p></footer></{scope}></body>"
        )
        assert md(html) == "Body.\n\nFiled under Notes"

    @pytest.mark.parametrize("role", ["main", "article"])
    def test_header_inside_role_container_is_content(self, role: str) -> None:
        html = f"<body><div role='{role}'><header><p>Intro</p></header><p>Body.</p></div></body>"
        assert md(html) == "Intro\n\nBody."

    def test_nav_inside_article_header_is_skipped(self) -> None:
        html = (
            "<body><article><header><nav><a href='/'>Home</a></nav><h1>Title</h1></header>"
            "<p>Body.</p></article></body>"
        )
        assert md(html) == "# Title\n\nBody."

    def test_page_header_and_footer_in_plain_wrappers_are_skipped(self) -> None:
        html = (
            "<body><div id='page'><header><p>Banner</p></header>"
            "<div><h1>Title</h1><p>Body.</p></div>"
            "<footer><p>Legal</p></footer></div></body>"
        )
        assert md(html) == "# Title\n\nBody."

    def test_article_header_h1_counts_as_content_h1(self) -> None:
        # The banner <h1> is the site name: the article brings its own.
        html = (
            "<body><header><h1>Example LLP</h1></header>"
            "<article><header><h1>Post</h1></header><p>Body.</p></article></body>"
        )
        assert md(html) == "# Post\n\nBody."


# ---------------------------------------------------------------------------
# 2. A link with no content never shows its own URL by default
# ---------------------------------------------------------------------------


class TestLinkWithNoContent:
    def test_hidden_fragment_permalink_in_heading(self) -> None:
        html = (
            '<h2><a class="heading-permalink" href="#experience" aria-hidden="true" title="">'
            "</a>Experience</h2>"
        )
        assert md(html) == "## Experience"
        assert txt(html) == "Experience"

    def test_fragment_only_link_without_aria_hidden(self) -> None:
        assert md('<h2><a href="#experience"></a>Experience</h2>') == "## Experience"

    def test_fragment_of_this_page_written_as_full_url(self) -> None:
        assert md(f'<h2><a href="{URL}#experience"></a>Experience</h2>') == "## Experience"

    def test_aria_hidden_link_to_another_page(self) -> None:
        html = '<p>See <a href="/other" aria-hidden="true"><i class="icon"></i></a> more</p>'
        assert md(html) == "See more"

    def test_empty_link_still_separates_words(self) -> None:
        assert txt('<p>a<a href="#x"> </a>b</p>') == "a b"

    def test_aria_label_is_the_link_text(self) -> None:
        html = (
            '<p><a href="https://social.example/firm" aria-label="Example on Social">'
            "<i></i></a></p>"
        )
        assert md(html) == "[Example on Social](https://social.example/firm)"

    def test_title_is_the_link_text(self) -> None:
        html = '<p><a href="/" title="Back to  homepage"><svg><path d="M0"/></svg></a></p>'
        # The title became the text; it is not repeated as the link title.
        assert md(html) == "[Back to homepage](https://site.example/)"

    def test_aria_label_wins_over_title(self) -> None:
        html = '<p><a href="/x" aria-label="Label" title="Title"></a></p>'
        assert md(html).startswith("[Label](")

    def test_descendant_aria_label_is_the_link_text(self) -> None:
        html = '<p><a href="/share"><span aria-label="Share by email"><svg></svg></span></a></p>'
        assert md(html) == "[Share by email](https://site.example/share)"

    def test_svg_title_is_the_link_text(self) -> None:
        html = '<p><a href="/feed"><svg><title>RSS feed</title><path d="M0"/></svg></a></p>'
        assert md(html) == "[RSS feed](https://site.example/feed)"

    def test_screen_reader_only_text_is_the_link_text(self) -> None:
        html = (
            '<p><a href="/feed"><i class="icon"></i><span class="sr-only">RSS feed</span></a></p>'
        )
        assert md(html) == "[RSS feed](https://site.example/feed)"

    def test_visible_text_is_not_replaced_by_aria_label(self) -> None:
        html = '<p><a href="/x" aria-label="Read more about X">More</a></p>'
        assert md(html) == "[More](https://site.example/x)"

    def test_aria_hidden_link_with_visible_text_is_kept(self) -> None:
        html = '<p><a href="#s" aria-hidden="true">#</a> Section</p>'
        assert md(html) == f"[#]({URL}#s) Section"

    def test_unnamed_link_to_another_resource_keeps_its_target(self) -> None:
        # Nothing names the link, but the target is information (a profile
        # page's only mention of an account): keep it, as assistive
        # technology does when it reads out the address.
        html = '<p><a href="https://social.example/in/pat"><i class="icon"></i></a></p>'
        assert md(html) == "[https://social.example/in/pat](https://social.example/in/pat)"

    @pytest.mark.parametrize(
        ("href", "shown"),
        [
            ("mailto:pat@site.example", "pat@site.example"),
            ("mailto:pat%2Bnews@site.example?subject=Hello", "pat+news@site.example"),
            ("tel:+15555550100", "+15555550100"),
        ],
    )
    def test_unnamed_mail_and_phone_links_show_the_address(self, href: str, shown: str) -> None:
        html = f'<p><a href="{href}"><i class="icon"></i></a></p>'
        assert txt(html) == shown
        assert md(html).endswith(f"]({href})")

    def test_mailto_without_address_falls_back_to_url(self) -> None:
        assert txt('<p><a href="mailto:?subject=Hi"></a></p>') == "mailto:?subject=Hi"

    @pytest.mark.parametrize("anchor", ["<a>", '<a name="top">', '<a href="">', '<a tabindex="0">'])
    def test_anchor_without_target_is_plain_text(self, anchor: str) -> None:
        html = f"<p>Open {anchor}<span>Page translations</span></a> here</p>"
        document = parse_html(html, url=URL)
        assert serialize_markdown(document).strip() == "Open Page translations here"
        assert not [n for b in document.body for n in walk(b) if isinstance(n, Link)]

    def test_empty_anchor_without_target_gives_nothing(self) -> None:
        assert md('<p>a <a name="x"></a>b</p>') == "a b"

    def test_image_link_is_the_image(self) -> None:
        html = '<p><a href="/y"><img src="/logo.png" alt="Logo"></a></p>'
        assert md(html) == "[![Logo](https://site.example/logo.png)](https://site.example/y)"

    def test_image_link_without_alt_is_not_a_bare_url(self) -> None:
        html = '<p><a href="/y"><img src="/logo.png"></a></p>'
        assert md(html) == "[![](https://site.example/logo.png)](https://site.example/y)"


# ---------------------------------------------------------------------------
# 3. A heading inside a link stays a heading
# ---------------------------------------------------------------------------

CARD = '<a href="/our-people/pat-example"><h3>Pat Example</h3><span>Partner</span></a>'
CARD_URL = "https://site.example/our-people/pat-example"


class TestHeadingInsideLink:
    def test_card_in_div(self) -> None:
        document = parse_html(f"<div>{CARD}</div>", url=URL)
        assert [type(b) for b in document.body] == [Heading, Paragraph]
        assert serialize_markdown(document).strip() == f"### [Pat Example]({CARD_URL})\n\nPartner"
        assert serialize_text(document).split() == ["Pat", "Example", "Partner"]

    def test_card_in_list_item(self) -> None:
        document = parse_html(f"<ul><li>{CARD}</li><li>{CARD}</li></ul>", url=URL)
        (lst,) = document.body
        assert isinstance(lst, BulletList)
        item = lst.children[0]
        assert [type(b) for b in item.children] == [Heading, Paragraph]
        out = serialize_markdown(document)
        assert f"- ### [Pat Example]({CARD_URL})" in out
        assert "Pat ExamplePartner" not in out

    def test_card_in_table_cell(self) -> None:
        document = parse_html(f"<table><tr><td>{CARD}</td></tr></table>", url=URL)
        headings = [n for b in document.body for n in walk(b) if isinstance(n, Heading)]
        assert len(headings) == 1
        assert isinstance(headings[0].children[0], Link)

    def test_card_with_wrappers_and_image(self) -> None:
        html = (
            '<div><a href="/our-people/pat-example">'
            '<div class="photo"><img src="/p.jpg" alt="Portrait"></div>'
            '<div class="body"><h3>Pat Example</h3><p>Partner</p><p>Springfield</p></div></a></div>'
        )
        assert md(html) == (
            "![Portrait](https://site.example/p.jpg)\n\n"
            f"### [Pat Example]({CARD_URL})\n\nPartner\n\nSpringfield"
        )

    def test_every_heading_in_the_link_is_linked(self) -> None:
        html = '<div><a href="/x"><h2>One</h2><h3>Two</h3></a></div>'
        assert md(html) == "## [One](https://site.example/x)\n\n### [Two](https://site.example/x)"

    def test_link_title_is_kept(self) -> None:
        html = '<div><a href="/x" title="Profile"><h3>Pat</h3></a></div>'
        assert md(html) == '### [Pat](https://site.example/x "Profile")'

    def test_unsafe_link_keeps_heading_without_link(self) -> None:
        html = '<div><a href="javascript:alert(1)"><h3>Pat</h3><span>Partner</span></a></div>'
        document = parse_html(html, url=URL)
        assert serialize_markdown(document).strip() == "### Pat\n\nPartner"
        assert not [n for b in document.body for n in walk(b) if isinstance(n, Link)]

    def test_heading_in_link_without_href(self) -> None:
        assert md("<div><a><h3>Pat</h3><span>Partner</span></a></div>") == "### Pat\n\nPartner"

    def test_empty_heading_in_link_falls_back_to_inline_link(self) -> None:
        html = '<div><a href="/x"><h3> </h3><span>Partner</span></a></div>'
        assert md(html) == "[Partner](https://site.example/x)"

    def test_blocks_without_heading_stay_one_link(self) -> None:
        # Unchanged: without a heading the link stays one inline link with
        # a line break per block.
        html = '<div><a href="/x"><div>Pat Example</div><div>Partner</div></a></div>'
        assert md(html) == "[Pat Example\\\nPartner](https://site.example/x)"

    def test_inline_heading_link_unchanged(self) -> None:
        assert (
            md('<h3><a href="/x">Pat Example</a></h3>')
            == "### [Pat Example](https://site.example/x)"
        )


class TestTouchingLinks:
    """Two links with nothing between them are never read as one word."""

    def test_touching_links_in_list_item(self) -> None:
        html = (
            '<ul><li><a href="/offices/springfield">Springfield</a>'
            '<a href="tel:+15555550100">+1 555 555 0100</a></li></ul>'
        )
        assert txt(html) == "- Springfield +1 555 555 0100"
        assert md(html) == (
            "- [Springfield](https://site.example/offices/springfield) "
            "[+1 555 555 0100](tel:+15555550100)"
        )

    def test_touching_links_in_paragraph(self) -> None:
        assert txt('<p><a href="/a">One</a><a href="/b">Two</a><a href="/c">Three</a></p>') == (
            "One Two Three"
        )

    def test_touching_links_inside_inline_wrapper(self) -> None:
        assert txt('<p><span><a href="/a">One</a><a href="/b">Two</a></span></p>') == "One Two"

    def test_link_followed_by_text_stays_joined(self) -> None:
        assert txt('<p><a href="/a">One</a>, <a href="/b">Two</a></p>') == "One, Two"
        assert txt('<p><a href="/a">re</a>start</p>') == "restart"

    def test_links_with_text_between_stay_as_written(self) -> None:
        assert txt('<p><a href="/a">A</a>/<a href="/b">B</a></p>') == "A/B"

    def test_empty_link_before_link_adds_no_space(self) -> None:
        html = '<h2><a href="#s" aria-hidden="true"></a><a href="/x">Title</a></h2>'
        assert md(html) == "## [Title](https://site.example/x)"

    def test_other_touching_inline_elements_stay_joined(self) -> None:
        assert txt("<p><b>W</b>ord and <i>Bold</i><b>Ital</b></p>") == "Word and BoldItal"


# ---------------------------------------------------------------------------
# 4. A heading is one line
# ---------------------------------------------------------------------------


class TestLineBreakInHeading:
    def test_br_in_heading_is_a_space(self) -> None:
        html = '<h1 class="name">Pat<br/>Example</h1>'
        assert md(html) == "# Pat Example"
        assert txt(html) == "Pat Example"

    def test_heading_ast_has_no_line_break(self) -> None:
        (h,) = parse_html("<h1>Pat<br>Example</h1>").body
        assert isinstance(h, Heading)
        assert not [n for n in walk(h) if isinstance(n, LineBreak)]
        assert extract_text(h) == "Pat Example"

    def test_br_with_surrounding_spaces(self) -> None:
        assert md("<h1>Pat <br> Example</h1>") == "# Pat Example"

    def test_br_inside_nested_inline(self) -> None:
        assert md("<h2><b>Pat<br>Example</b></h2>") == "## **Pat Example**"
        assert md('<h2><a href="/x">Pat<br>Example</a></h2>') == (
            "## [Pat Example](https://site.example/x)"
        )

    def test_block_children_of_heading(self) -> None:
        assert md("<h1><div>Pat</div><div>Example</div></h1>") == "# Pat Example"

    def test_leading_and_trailing_br(self) -> None:
        assert md("<h1><br>Pat Example<br></h1>") == "# Pat Example"

    def test_only_br_gives_no_heading(self) -> None:
        assert parse_html("<h1><br></h1>").body == ()

    def test_br_in_paragraph_is_still_a_line_break(self) -> None:
        html = "<p>Pat<br/>Example</p>"
        assert md(html) == "Pat\\\nExample"
        assert txt(html) == "Pat\nExample"
        (p,) = parse_html(html).body
        assert extract_text(p) == "Pat\nExample"

    def test_br_between_words_never_glues_in_any_text_output(self) -> None:
        for html in ("<h1>Pat<br>Example</h1>", "<p>Pat<br>Example</p>", "<li>Pat<br>Example</li>"):
            document = parse_html(f"<ul>{html}</ul>" if html.startswith("<li") else html)
            for out in (
                serialize_text(document),
                serialize_markdown(document),
                "".join(extract_text(b) for b in document.body),
            ):
                assert "PatExample" not in out


class TestMarkdownSerializerHeadingIsOneLine:
    """The serializer guarantee holds for any AST, not only parsed HTML."""

    def test_line_break_node_in_heading(self) -> None:
        document = doc(heading(1, text("Pat"), linebreak(), text("Example")))
        assert serialize_markdown(document).strip() == "# Pat Example"

    def test_soft_break_node_in_heading(self) -> None:
        document = doc(heading(2, text("Pat"), softbreak(), text("Example")))
        assert serialize_markdown(document).strip() == "## Pat Example"

    def test_setext_heading_with_breaks_round_trips_as_one_line(self) -> None:
        document = parse_markdown("Pat\\\nExample\n===\n\nA\nB\n---\n")
        out = serialize_markdown(document)
        assert out == "# Pat Example\n\n## A B\n"
        assert [type(b) for b in parse_markdown(out).body] == [Heading, Heading]

    def test_break_next_to_space_does_not_double_the_space(self) -> None:
        document = doc(heading(1, text("Pat "), linebreak(), text(" Example")))
        assert serialize_markdown(document).strip() == "# Pat Example"

    def test_line_break_in_paragraph_unchanged(self) -> None:
        document = doc(paragraph(text("Pat"), linebreak(), text("Example")))
        assert serialize_markdown(document).strip() == "Pat\\\nExample"
