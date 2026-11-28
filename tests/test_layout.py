from pageturn.ocr.layout import Line, find_gutter, layout_result

H = 0.02


def page_lines(x0: float, width: float, label: str) -> list[Line]:
    rows = [
        ("The quick brown fox jumps over the inter-", 0.10, 0.0),
        ("esting dog and keeps running.", 0.125, 0.0),
        ("Second paragraph starts after a gap.", 0.20, 0.0),
        ("An indented paragraph follows directly.", 0.225, 0.03),
        ("More text on the same page here.", 0.30, 0.0),
        (label, 0.92, width / 2 - 0.02),
    ]
    return [Line(text, 1.0, x0 + indent, y, x0 + width, y + H) for text, y, indent in rows]


def spread_lines() -> list[Line]:
    return page_lines(0.05, 0.40, "12") + page_lines(0.55, 0.40, "13")


def test_spread_is_split_at_the_gutter_with_labels():
    result = layout_result(spread_lines())
    assert [p.position for p in result.pages] == ["left", "right"]
    assert [p.label for p in result.pages] == ["12", "13"]
    assert result.legible and not result.issues


def test_hyphenated_line_break_is_rejoined_and_paragraphs_are_kept():
    left = layout_result(spread_lines()).pages[0].text.split("\n\n")
    assert left[0] == "The quick brown fox jumps over the interesting dog and keeps running."
    assert left[1] == "Second paragraph starts after a gap."
    assert left[2] == "An indented paragraph follows directly."  # indent alone starts a paragraph


def test_real_hyphen_before_capital_is_kept():
    lines = [Line("a well-", 1, 0.1, 0.1, 0.5, 0.12), Line("Known author", 1, 0.1, 0.125, 0.5, 0.145)]
    assert layout_result(lines).pages[0].text == "a well- Known author"


def test_single_page_is_not_split():
    result = layout_result(page_lines(0.55, 0.40, "13"))
    assert [p.position for p in result.pages] == ["single"]


def test_find_gutter_ignores_a_gap_with_text_on_one_side_only():
    assert find_gutter(page_lines(0.05, 0.40, "12")) is None


def test_text_touching_the_edge_is_flagged():
    lines = spread_lines() + [Line("cut off wo", 1.0, 0.05, 0.5, 0.2, 0.52), Line("rd", 1.0, 0.9, 0.5, 1.0, 0.52)]
    result = layout_result(lines)
    assert not result.legible
    assert any("edge" in i for i in result.issues)


def test_low_confidence_text_is_flagged():
    lines = [Line(ln.text, 0.3, ln.x0, ln.y0, ln.x1, ln.y1) for ln in spread_lines()]
    result = layout_result(lines)
    assert not result.legible
    assert any("low OCR confidence" in i for i in result.issues)


def test_no_text_is_reported_not_crashed():
    result = layout_result([])
    assert result.pages[0].text == "" and "no text found" in result.issues
