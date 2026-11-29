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


def test_tilted_real_vision_spread_splits_and_extracts_corner_labels():
    # Real Vision bounding boxes from a ~7 deg tilted spread (text anonymised).
    # Note that LEFT HEADER (x1=0.5016) overlaps R body line 40 (x0=0.4983) in raw x,
    # and corner label "97" sits lower in raw y than the first right-page body line.
    lines = [
        Line("96", 1.0, 0.1512, 0.0233, 0.1642, 0.0349),
        Line("LEFT HEADER", 1.0, 0.4031, 0.0343, 0.5016, 0.084),
        Line("L body line 02 sample text.", 1.0, 0.1472, 0.0429, 0.4991, 0.1164),
        Line("L body line 03 sample text.", 1.0, 0.1474, 0.0635, 0.4959, 0.1326),
        Line("L body line 04 sample text.", 1.0, 0.146, 0.0813, 0.4962, 0.1562),
        Line("L body line 21 sample text.", 1.0, 0.1427, 0.4269, 0.4716, 0.4942),
        Line("L body line 22 sample text.", 1.0, 0.1413, 0.4458, 0.4703, 0.5141),
        Line("L body line 40 sample text.", 1.0, 0.1305, 0.7756, 0.4471, 0.8745),
        Line("L body line 41 sample text.", 1.0, 0.1387, 0.7905, 0.4459, 0.89),
        Line("L body line 42 sample text.", 1.0, 0.1392, 0.7995, 0.2566, 0.8574),
        Line("RIGHT HEADER", 1.0, 0.5431, 0.0622, 0.6414, 0.0836),
        Line("R body line 01 sample text.", 1.0, 0.5399, 0.0874, 0.9009, 0.1523),
        Line("97", 1.0, 0.8895, 0.1047, 0.9026, 0.1143),
        Line("R body line 03 sample text.", 1.0, 0.5371, 0.1072, 0.8983, 0.1738),
        Line("R body line 04 sample text.", 1.0, 0.5358, 0.1284, 0.8981, 0.1933),
        Line("R body line 21 sample text.", 1.0, 0.518, 0.47, 0.8714, 0.5246),
        Line("R body line 22 sample text.", 1.0, 0.5165, 0.489, 0.87, 0.5442),
        Line("R body line 40 sample text.", 1.0, 0.4983, 0.842, 0.8495, 0.9149),
        Line("R body line 41 sample text.", 1.0, 0.5069, 0.8596, 0.8482, 0.9289),
        Line("R body line 42 sample text.", 1.0, 0.5054, 0.8746, 0.6668, 0.9268),
    ]
    result = layout_result(lines)
    assert [p.position for p in result.pages] == ["left", "right"]
    assert [p.label for p in result.pages] == ["96", "97"]
    assert result.legible and not result.issues
    assert len(result.lines) == len(lines)


def test_numbered_footnote_is_not_mistaken_for_a_page_number():
    lines = [
        Line("RUNNING HEADER", 1.0, 0.25, 0.05, 0.45, 0.07),
        Line("Body line one.", 1.0, 0.10, 0.10, 0.45, 0.12),
        Line("Body line two.", 1.0, 0.10, 0.13, 0.45, 0.15),
        Line("11 See footnote reference here.", 1.0, 0.10, 0.90, 0.45, 0.92),
    ]
    result = layout_result(lines)
    assert result.pages[0].label is None


def test_narrow_paperback_gutter_splits_cleanly():
    # Matches Step 3 capture_0001.json where tight spine curvature left a 0.006 wide gutter.
    lines = page_lines(0.12, 0.317, "176") + page_lines(0.443, 0.31, "177")
    result = layout_result(lines)
    assert [p.position for p in result.pages] == ["left", "right"]
    assert [p.label for p in result.pages] == ["176", "177"]
