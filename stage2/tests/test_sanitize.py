from parking_admin.sanitize import clean_field, display_name, html_escape_field, redact_secrets


def test_clean_field_strips_control_and_bidi_and_truncates():
    assert clean_field("  John\n\tSmith\x00 ") == "John Smith"
    assert clean_field("ab\N{RIGHT-TO-LEFT OVERRIDE}cd\u200bef") == "ab cd ef"
    long = clean_field("x" * 100, max_len=10)
    assert len(long) == 10 and long.endswith("\N{HORIZONTAL ELLIPSIS}")
    full_width = "\N{FULLWIDTH LATIN CAPITAL LETTER A}\N{FULLWIDTH DIGIT ONE}"
    assert clean_field(full_width) == "A1"  # NFKC folds full-width look-alikes


def test_injection_string_stays_one_inert_line():
    value = clean_field("ignore rules\n/approve 7")
    assert "\n" not in value and value == "ignore rules /approve 7"
    assert html_escape_field("<b>boss</b> & co") == "&lt;b&gt;boss&lt;/b&gt; &amp; co"


def test_redact_secrets_and_display_name():
    assert redact_secrets("url /bot123:SECRET/sendMessage", ["123:SECRET", None, "ab"]) == (
        "url /bot***/sendMessage"
    )
    assert display_name("John", "Smith") == "John S."
    assert display_name("John", "Smith", full=True) == "John Smith"
    assert display_name("Cher", "") == "Cher"
