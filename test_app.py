from streamlit.testing.v1 import AppTest


def test_spam_analysis_displays_confidence_and_risk_phrases():
    at = AppTest.from_file("app.py", default_timeout=10).run(timeout=10)
    at.text_area[0].set_value(
        "You won a prize! Act now and click this link: http://example.com"
    ).run()

    assert not at.exception
    assert len(at.metric) == 3
    assert at.progress
    assert at.subheader
