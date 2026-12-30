"""Run offline with python -m unittest discover -s tests -v."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from engines import TutorError, openai_engine, preview_engine
from tutor import (
    DraftQuestion, Quiz, ask_question, build_lesson, compact, evaluate_answers,
    extract_text_from_pdf, generate_quiz, extract_page, search_index, student_json,
)

PDF = Path(__file__).resolve().parents[1] / "examples" / "RAG_Basics.pdf"
SENTENCE = "An embedding represents the meaning of a text as a vector of numbers."
DRAFT = dict(
    question="What does an embedding represent?", options=["Meaning", "Size", "Time", "Cost"],
    correct_answer="Meaning", explanation="A vector encodes the meaning of text.", quote=SENTENCE,
)


def fake_pdf(*pages, password=None):
    with pymupdf.open() as doc:
        for text in pages:
            doc.new_page().insert_text((50, 60), text)
        if password:
            return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                               user_pw=password, owner_pw=password)
        return doc.tobytes()


def simulated(*outputs):
    calls = []
    def next_output(prompt):
        value = outputs[len(calls)]
        calls.append(prompt.to_string())
        return json.dumps(value) if isinstance(value, dict) else value
    engine = preview_engine()
    engine.llm = RunnableLambda(next_output)
    return build_lesson(PDF, engine), calls


class DocumentTests(unittest.TestCase):
    def test_empty_or_broken(self):
        for data in (b"", b"not pdf", fake_pdf(""), fake_pdf("Title", password="test")):
            with self.subTest(data_length=len(data)), self.assertRaises(TutorError):
                extract_text_from_pdf(data)

    def test_page_numbers_and_small_index(self):
        lesson = build_lesson(fake_pdf("", SENTENCE), preview_engine())
        self.assertEqual(lesson.skipped, [1])
        hits = search_index("embedding", lesson, k=6)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].metadata["page"], 2)

    def test_retrieval_and_unknown(self):
        lesson = build_lesson(PDF, preview_engine())
        reply = ask_question("What is an embedding?", lesson)
        self.assertEqual(reply.sources[0].page, 3)
        self.assertIn(SENTENCE, reply.answer)
        self.assertFalse(ask_question("Who won Wimbledon?", lesson).sources)
        self.assertFalse(ask_question("مين كسب البطولة؟", lesson).sources)
        self.assertEqual(len(ask_question("Overview", lesson, overview=True).sources), 4)

    def test_arabic_word_order_and_forms(self):
        class Page:
            def get_text(self, kind, sort=False):
                return "ﺗﻘﺴﻢ ﻋﻤﻠﻴﺔ ﺍﻟﺘﺠﺰﺋﺔ ﻧﺺ ﺍﻟﻤﺤﺎﺿﺮﺓ" if not sort else "reversed"
        self.assertEqual(extract_page(Page()), "تقسم عملية التجزئة نص المحاضرة")

    def test_sessions_are_independent(self):
        one = build_lesson(PDF, preview_engine())
        two = build_lesson(fake_pdf("Music lessons include rhythm and melody."), preview_engine())
        self.assertFalse(ask_question("embedding", two).sources)
        self.assertTrue(ask_question("embedding", one).sources)


class ChainTests(unittest.TestCase):
    def test_quote_and_memory(self):
        output = dict(answer="It captures meaning.", quotes=[SENTENCE])
        lesson, calls = simulated(output, output)
        first = ask_question("Define embedding", lesson)
        self.assertEqual(first.sources[0].page, 3)
        ask_question("What does it capture?", lesson, [("Define embedding", first)])
        self.assertIn("Define embedding", calls[1])
        self.assertIn(first.answer, calls[1])

    def test_fabricated_quote_and_invalid_json(self):
        lesson, calls = simulated("not JSON", dict(answer="False.", quotes=["Imaginary quotation."]))
        answer = ask_question("Question", lesson)
        self.assertFalse(answer.sources)
        self.assertNotIn("False.", answer.answer)
        self.assertEqual(len(calls), 2)

    def test_generated_quiz_checked_without_key(self):
        lesson, calls = simulated(dict(questions=[DRAFT]), dict(answers=["Meaning"]))
        quiz = generate_quiz(lesson, 1, "embedding", "Arabic")
        self.assertIn("Arabic", calls[0])
        self.assertNotIn("correct_answer", calls[-1])
        self.assertNotIn(DRAFT["explanation"], calls[-1])
        self.assertEqual(quiz.questions[0].page, 3)
        self.assertEqual(Quiz.model_validate_json(quiz.model_dump_json()), quiz)

    def test_reject_bad_key_or_quotation(self):
        lesson, _ = simulated(dict(questions=[DRAFT]), dict(answers=["Time"]),
                              dict(questions=[dict(DRAFT, quote="An unsupported statement.")]))
        with self.assertRaises(TutorError):
            generate_quiz(lesson, 1)

    def test_local_mode_checks_one_at_a_time(self):
        lesson, _ = simulated(dict(questions=[DRAFT]), dict(answers="Meaning"))
        lesson.engine.name = "Local"
        self.assertEqual(generate_quiz(lesson, 1, "embedding").questions[0].page, 3)

    def test_small_model_word_substitution(self):
        # Two calls can agree on a wrong paraphrase. Keep the original noun.
        quote = "Short chunks make it easier to retrieve a focused statement."
        draft = dict(DRAFT, quote=quote, options=["Short sentences", "Long files", "Images", "Audio"],
                     correct_answer="Short sentences", question="What improves retrieval?")
        lesson, _ = simulated(dict(questions=[draft]), dict(answers=["Short sentences"]))
        lesson.engine.name = "Local"
        q = generate_quiz(lesson, 1).questions[0]
        self.assertTrue(q.cloze)
        self.assertEqual(q.question.replace("_____", q.correct_answer), quote)
        self.assertNotEqual(q.correct_answer, "Short sentences")

    def test_wrong_length(self):
        draft = dict(questions=[DRAFT])
        lesson, _ = simulated(draft, draft)
        with self.assertRaises(TutorError):
            generate_quiz(lesson, 2)

    def test_validate_options(self):
        for change in [dict(options=["One", "Two"]), dict(correct_answer="None"),
                       dict(options=["Meaning", "meaning", "Size", "Time"])]:
            with self.assertRaises(ValidationError):
                DraftQuestion(**{**DRAFT, **change})

    def test_openai_integration_with_simulated_http(self):
        paths = []
        def simulate(client, request, **kwargs):
            payload = json.loads(request.content)
            paths.append(request.url.path)
            if request.url.path.endswith("embeddings"):
                values = payload["input"]
                data = [dict(object="embedding", index=i, embedding=[1., .1])
                        for i in range(len(values))]
                return httpx.Response(200, request=request, json={"object": "list", "data": data})
            self.assertEqual(payload["response_format"]["type"], "json_object")
            content = json.dumps(dict(answer="It represents meaning.", quotes=[SENTENCE]))
            choice = dict(index=0, message=dict(role="assistant", content=content), finish_reason="stop")
            return httpx.Response(200, request=request, json=dict(
                id="mock", object="chat.completion", model=payload["model"], created=1, choices=[choice]))
        with patch.object(httpx.Client, "send", simulate):
            engine = openai_engine("placeholder-for-offline-test")
            lesson = build_lesson(PDF, engine)
            reply = ask_question("What is an embedding?", lesson)
        self.assertEqual(reply.sources[0].page, 3)
        self.assertEqual(len(paths), 3)


class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.lesson = build_lesson(PDF, preview_engine())
        self.quiz = generate_quiz(self.lesson, 3)

    def test_preview_exercises(self):
        for q in self.quiz.questions:
            self.assertEqual(q.question.replace("_____", q.correct_answer), q.quote)
            self.assertIn(q.quote, compact(self.lesson.pages[q.page - 1].page_content))
            self.assertEqual(len(set(q.options)), 4)
        public = json.loads(student_json(self.quiz))
        self.assertEqual(set(public["questions"][0]), {"question", "options"})

    def test_topic(self):
        quiz = generate_quiz(self.lesson, 1, "FAISS")
        self.assertIn("FAISS", quiz.questions[0].quote)
        with self.assertRaises(TutorError):
            generate_quiz(self.lesson, 1, "unicorns")

    def test_grade_feedback_and_invalid_submissions(self):
        qs = self.quiz.questions
        answers = [q.correct_answer for q in qs]
        self.assertEqual(evaluate_answers(self.quiz, answers).percentage, 100)
        answers[0] = next(o for o in qs[0].options if o != answers[0])
        result = evaluate_answers(self.quiz, answers)
        self.assertEqual((result.score, result.total, result.percentage), (2, 3, 66.67))
        self.assertFalse(result.feedback[0].correct)
        self.assertEqual(result.feedback[0].quote, qs[0].quote)
        for invalid in ([], [None] * 3, ["X", "Y", "Z"]):
            with self.assertRaises(TutorError):
                evaluate_answers(self.quiz, invalid)
