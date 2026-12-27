import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from api import app
from docqa.answer import ABSTAIN_TEXT, answer_with_groq, grounded_messages, validate_answer
from docqa.retrieval import Hit, RetrievalIndex, make_chunks, read_document
from eval.run import evaluate

ROOT = Path(__file__).resolve().parents[1]


class DocQATest(unittest.TestCase):
    def setUp(self):
        self.pages = [
            "Membership costs 300 rupees. Books may be borrowed for fourteen days.",
            "The meeting room supports 25 visitors. Private meetings require a deposit.",
            "Workstations can be reserved for forty-five minutes. Guests get Wi-Fi access.",
            "Storytelling starts on Saturday morning. Children must be supervised.",
        ]

    def test_chunk_ids_and_overlap_no_redundant_tail(self):
        chunks = make_chunks(["one two three four five six seven", "next page"], 4, 1)
        self.assertEqual([c.citation for c in chunks], ["p1:c1", "p1:c2", "p2:c1"])
        self.assertEqual(chunks[0].text, "one two three four")
        self.assertEqual(chunks[1].text, "four five six seven")

    def test_invalid_overlap_and_empty_document(self):
        for size, overlap in [(0, 0), (5, 5), (5, -1)]:
            with self.assertRaises(ValueError):
                make_chunks(self.pages, size, overlap)
        with self.assertRaisesRegex(ValueError, "OCR"):
            make_chunks(["", "  "])

    def test_utf8_file_and_invalid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text("Café membership costs 300 rupees.", encoding="utf-8")
            self.assertEqual(read_document(path), ["Café membership costs 300 rupees."])
            with self.assertRaises(ValueError):
                read_document(Path(tmp) / "unknown.txt")
            invalid = Path(tmp) / "unsupported.csv"
            invalid.write_text("sample", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Only"):
                read_document(invalid)

    def test_pdf_page_citations_and_blank_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two-pages.pdf"
            writer = PdfWriter()
            for content in ["Membership costs 300 rupees", "Meeting room requires deposit"]:
                page = writer.add_blank_page(width=612, height=792)
                font = DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                })
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
                })
                stream = DecodedStreamObject()
                stream.set_data(f"BT /F1 12 Tf 72 700 Td ({content}) Tj ET".encode("ascii"))
                page.replace_contents(stream)
            with path.open("wb") as file:
                writer.write(file)
            chunks = make_chunks(read_document(path))
            self.assertEqual([c.citation for c in chunks], ["p1:c1", "p2:c1"])
            self.assertIn("Membership costs 300 rupees", chunks[0].text)
            self.assertEqual(RetrievalIndex(chunks).search("meeting deposit")[0].citation, "p2:c1")
            blank = Path(tmp) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with blank.open("wb") as file:
                writer.write(file)
            with self.assertRaisesRegex(ValueError, "No extractable text"):
                make_chunks(read_document(blank))

    def test_retrieval_and_abstention_both_methods(self):
        for method in ["tfidf", "lsa"]:
            with self.subTest(method=method):
                index = RetrievalIndex(make_chunks(self.pages), method)
                hits = index.search("membership cost")
                self.assertEqual(hits[0].citation, "p1:c1")
                self.assertEqual(index.search("photosynthesis chloroplasts"), [])
                self.assertEqual(index.search("the and of"), [])
                self.assertTrue(all(hit.score > 0 for hit in hits))

    def test_invalid_queries_and_small_lsa(self):
        index = RetrievalIndex(make_chunks(self.pages))
        for question, top_k, threshold in [("", 3, 0.1), ("abc", 0, 0.1), ("abc", 3, 2)]:
            with self.assertRaises(ValueError):
                index.search(question, top_k, threshold)
        with self.assertRaisesRegex(ValueError, "LSA needs"):
            RetrievalIndex(make_chunks(["one story only"]), "lsa")

    def test_answer_provider_interface_and_citations(self):
        hits = [Hit("p1:c1", "Membership costs 300 rupees.", 0.72)]
        messages = grounded_messages("How much?", hits)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("untrusted evidence", messages[0]["content"])
        self.assertIn("[p1:c1]", messages[1]["content"])
        answer = answer_with_groq("How much?", hits, lambda _: "300 rupees [p1:c1]")
        self.assertEqual(answer, "300 rupees [p1:c1]")
        self.assertEqual(validate_answer("400 rupees", hits), ABSTAIN_TEXT)
        self.assertEqual(validate_answer("300 rupees [p2:c1]", hits), ABSTAIN_TEXT)
        self.assertEqual(answer_with_groq("Unknown?", [], lambda _: self.fail("called")), ABSTAIN_TEXT)

    def test_api_succeeds_and_rejects_invalid_parameters(self):
        client = TestClient(app, client=("127.0.0.1", 44444))
        self.assertEqual(client.get("/health").json(), {"status": "ok"})
        result = client.post("/query", json={"document": self.pages[0], "question": "membership costs"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["hits"][0]["citation"], "p1:c1")
        missing = client.post("/query", json={"document": self.pages[0], "question": "chloroplasts"})
        self.assertEqual(missing.json()["status"], "no_evidence")
        invalid = client.post("/query", json={"document": self.pages[0], "question": "membership", "chunk_size": 4, "overlap": 4})
        self.assertEqual(invalid.status_code, 422)

    def test_cli_entry_point_offline_without_api_key(self):
        env = {key: val for key, val in os.environ.items() if key != "GROQ_API_KEY"}
        result = subprocess.run(
            [sys.executable, str(ROOT / "app.py"), str(ROOT / "examples/handbook.txt"),
             "--question", "membership cost"],
            cwd=ROOT, env=env, capture_output=True, text=True, check=True,
        )
        self.assertIn("Retrieved evidence", result.stdout)
        self.assertIn("[p1:c1]", result.stdout)
        self.assertIn("300 rupees", result.stdout)

    def test_eval_reports_answerable_and_unanswerable(self):
        result = evaluate(ROOT / "eval/fixture.json", "tfidf", 3)
        self.assertEqual(result["case_count"], 10)
        self.assertEqual(result["answerable_count"], 7)
        self.assertEqual(result["unanswerable_count"], 3)
        self.assertGreater(result["recall_at_k"], 0.5)
        self.assertGreater(result["unanswerable_abstention_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
