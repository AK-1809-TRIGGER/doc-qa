import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from demo.demo_support import (
    MAX_UPLOAD_BYTES,
    bounded_chunks,
    sample_pages,
    text_pages,
)

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class PublicDemoTests(unittest.TestCase):
    def test_sample_is_real_six_page_pdf(self):
        pages = sample_pages()
        self.assertEqual(len(pages), 6)
        self.assertIn("300 rupees", pages[0])
        self.assertIn("500 rupees", pages[3])

    def test_upload_bounds(self):
        for payload in (b"x" * (MAX_UPLOAD_BYTES + 1), b"\xff", b"bad\x00", b"x" * 60001):
            with self.assertRaises(ValueError):
                text_pages(payload)
        self.assertEqual(text_pages(b"A sample."), ["A sample."])
        with self.assertRaises(ValueError):
            bounded_chunks(["x " * 30000])

    def _search(self, method=None, question=None):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
        self.assertFalse(app.exception)
        if method:
            app.radio[1].set_value(method)
        if question:
            app.text_input[0].set_value(question)
        button = next(b for b in app.button if b.label == "Find evidence")
        app = button.click().run(timeout=30)
        self.assertFalse(app.exception)
        return app

    def test_tfidf_ui(self):
        app = self._search()
        self.assertTrue(any("300 rupees" in t.value for t in app.text))
        self.assertTrue(any("[p1:c1]" in m.value for m in app.markdown))

    def test_lsa_ui(self):
        app = self._search(method="LSA (local dense)")
        self.assertTrue(any("300 rupees" in t.value for t in app.text))
        self.assertTrue(any("[p1:c1]" in m.value for m in app.markdown))

    def test_abstention_ui(self):
        app = self._search(question="Who discovered penicillin?")
        self.assertTrue(any("No matching evidence" in w.value for w in app.warning))


if __name__ == "__main__":
    unittest.main()
