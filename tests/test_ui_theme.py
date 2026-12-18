"""The design layer: stylesheet safety, escaping of dynamic values and result charts."""

from src.ui import components, theme


def test_stylesheet_survives_the_html_sanitizer():
    css = theme.stylesheet()
    # st.html drops a <style> block whose text looks like markup, so none may appear in it.
    assert "<" not in css and ">" in css
    assert "$" not in css and ".cl-hero" in css and ".cl-i-search" in css


def test_untrusted_text_is_escaped_in_every_component():
    evil = '<img src=x onerror=alert(1)>"'
    built = [
        components.pill(evil), components.cite_chips([evil]), components.note(evil),
        components.steps([{"step": evil, "detail": evil, "elapsed_s": 0.1}]),
        components.bar_chart(evil, [(evil, 0.5, evil)]), components.metric_card(evil, evil, evil),
        components.compare_table([evil], [(evil, [(evil, [(evil, evil)])])]),
        components.page_header(evil, evil), components.meter(evil, 1, 2),
        components.status_line(evil, evil, ""), components.chips([evil]),
    ]
    for markup in built:
        assert "<img" not in markup


def test_bar_widths_stay_within_bounds():
    markup = components.bar_chart("x", [("a", 2.0, "2"), ("b", -1.0, "-1"), ("c", 0.25, "0.25")])
    assert "--w:100.0%" in markup and "--w:0.0%" in markup and "--w:25.0%" in markup


def test_meter_handles_an_empty_capacity():
    assert "width:0%" in components.meter("Files", 0, 0)
