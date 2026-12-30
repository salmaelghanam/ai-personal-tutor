"""Local SQLite history for one student. The database is outside the project folder."""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from adaptive import Progress
from engines import TutorError
from tutor import MAX_QUIZ, Quiz, Reply, Result, compact, score_feedback

DB_PATH = Path(os.getenv("TUTOR_DATA_DIR") or Path.home() / ".ai_personal_tutor") / "progress.sqlite3"


class StorageError(Exception):
    """Safe to show to the person using the app."""


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass
class SavedAttempt:
    number: int
    when: str
    kind: str
    language: str
    targets: tuple
    result: Result
    quiz: Quiz | None


@dataclass
class SavedLesson:
    progress: Progress
    attempts: list[SavedAttempt]
    chat: list


SCHEMA = """
CREATE TABLE IF NOT EXISTS lectures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    pages INTEGER NOT NULL,
    touched TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lecture INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    event TEXT NOT NULL,
    created TEXT NOT NULL,
    kind TEXT NOT NULL,
    language TEXT NOT NULL,
    targets TEXT NOT NULL,
    total INTEGER NOT NULL,
    score INTEGER NOT NULL,
    percent REAL NOT NULL,
    report TEXT NOT NULL,
    quiz TEXT,
    UNIQUE(lecture, event)
);
CREATE INDEX IF NOT EXISTS by_lecture ON attempts(lecture, id);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lecture INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    reply TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_lecture ON messages(lecture, id);
"""


class StudyStore:
    def __init__(self, path=DB_PATH):
        self.path = Path(path)

    @contextmanager
    def connection(self, write=False):
        db = None
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=4)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nPRAGMA user_version=1;\nCOMMIT;")
            elif version != 1:
                raise StorageError("This local history needs a different app version.")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise StorageError("تعذّر الوصول لسجل المذاكرة. راجعي المساحة المتاحة وصلاحية الكتابة.") from exc
        finally:
            if db is not None:
                db.close()

    def open_pdf(self, data, name, pages):
        # Identical bytes identify a lecture, even if its file name changes.
        digest = fingerprint(data)
        with self.connection(True) as db:
            db.execute("""INSERT INTO lectures(digest, name, pages, touched) VALUES(?,?,?,?)
                       ON CONFLICT(digest) DO UPDATE SET name=excluded.name,
                       pages=excluded.pages, touched=excluded.touched""",
                       (digest, Path(name).name, pages, now()))
            return db.execute("SELECT id FROM lectures WHERE digest=?", (digest,)).fetchone()[0]

    @staticmethod
    def check(db, doc):
        if not db.execute("SELECT 1 FROM lectures WHERE id=?", (doc,)).fetchone():
            raise StorageError("السجل اتحذف. افتحي المحاضرة من جديد لحفظ التقدّم.")

    def save_chat(self, doc, question, reply):
        # focus is normally excluded from the public Reply JSON. Keep it for follow-ups.
        payload = {**reply.model_dump(), "focus": reply.focus}
        with self.connection(True) as db:
            self.check(db, doc)
            db.execute("INSERT INTO messages(lecture,question,reply) VALUES(?,?,?)",
                       (doc, question, encode(payload)))
            db.execute("""DELETE FROM messages WHERE lecture=? AND id NOT IN
                       (SELECT id FROM messages WHERE lecture=? ORDER BY id DESC LIMIT 30)""",
                       (doc, doc))
            db.execute("UPDATE lectures SET touched=? WHERE id=?", (now(), doc))

    def clear_chat(self, doc):
        with self.connection(True) as db:
            self.check(db, doc)
            db.execute("DELETE FROM messages WHERE lecture=?", (doc,))

    @staticmethod
    def _load(db, doc, include_chat):
        progress, attempts, history = Progress(), [], []
        rows = db.execute("SELECT * FROM attempts WHERE lecture=? ORDER BY id", (doc,))
        try:
            # Replaying in order preserves the target indices used by adaptive quizzes.
            for n, row in enumerate(rows, 1):
                result = Result.model_validate_json(row["report"])
                quiz = Quiz.model_validate_json(row["quiz"]) if row["quiz"] else None
                targets = tuple(json.loads(row["targets"]))
                progress.submit(n, result, targets)
                attempts.append(SavedAttempt(n, row["created"], row["kind"],
                                             row["language"], targets, result, quiz))
            if include_chat:
                for row in db.execute("SELECT question,reply FROM messages WHERE lecture=? ORDER BY id", (doc,)):
                    history.append((row["question"], Reply.model_validate_json(row["reply"])))
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise StorageError("تعذّرت قراءة سجل المحاضرة. البيانات الأصلية محفوظة من غير تغيير.") from exc
        return SavedLesson(progress, attempts, history)

    def load(self, doc, include_chat=True):
        with self.connection() as db:
            self.check(db, doc)
            return self._load(db, doc, include_chat)

    def record(self, doc, event, result, language, targets=(), quiz=None, kind="quiz"):
        """Commit a graded attempt once, including if a tab resubmits the same event."""
        report = result.model_dump_json()
        with self.connection(True) as db:
            self.check(db, doc)
            if kind == "import" and db.execute(
                    "SELECT 1 FROM attempts WHERE lecture=? AND report=?", (doc, report)).fetchone():
                raise TutorError("النتيجة دي موجودة بالفعل في سجل المحاضرة.")
            stamp = now()
            db.execute("""INSERT INTO attempts(lecture,event,created,kind,language,targets,
                       total,score,percent,report,quiz) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(lecture,event) DO NOTHING""",
                       (doc, event, stamp, kind, language, encode(list(targets)), result.total,
                        result.score, result.percentage, report, quiz.model_dump_json() if quiz else None))
            db.execute("UPDATE lectures SET touched=? WHERE id=?", (stamp, doc))
            return self._load(db, doc, False).progress

    def overview(self):
        with self.connection() as db:
            docs = db.execute("""SELECT l.id,l.name,l.digest,l.pages,l.touched,
                              COUNT(a.id) AS attempts, AVG(a.percent) AS average
                              FROM lectures l LEFT JOIN attempts a ON a.lecture=l.id
                              GROUP BY l.id ORDER BY l.touched DESC""").fetchall()
            totals = db.execute("""SELECT COUNT(*) AS attempts, COALESCE(SUM(total),0) AS questions,
                                AVG(percent) AS average FROM attempts""").fetchone()
            return [dict(row) for row in docs], dict(totals)

    def delete_lecture(self, doc):
        with self.connection(True) as db:
            self.check(db, doc)
            db.execute("DELETE FROM lectures WHERE id=?", (doc,))


def import_result(store, doc, lesson, data):
    """Accept the tutor's previous Results JSON only when its evidence matches this PDF."""
    if not data or len(data) > 512_000:
        raise TutorError("اختاري ملف Results JSON بحجم لا يزيد عن 500 كيلوبايت.")
    try:
        result = Result.model_validate_json(data)
    except (ValidationError, ValueError) as exc:
        raise TutorError("اختاري ملف Results JSON اللي نزّلتيه بعد التصحيح.") from exc
    if not 1 <= len(result.feedback) <= MAX_QUIZ:
        raise TutorError("عدد الأسئلة غير صالح.")
    pages = {p.metadata["page"]: compact(p.page_content) for p in lesson.pages}
    for item in result.feedback:
        part = compact(item.quote)
        if not 12 <= len(part) <= 500 or part not in pages.get(item.page, ""):
            raise TutorError("مقتطفات النتيجة مش مطابقة لصفحات المحاضرة المفتوحة.")
        values = (item.question, item.selected, item.correct_answer, item.explanation)
        if (not all(0 < len(v) <= 500 for v in values) or len(item.topic) > 80 or
                item.correct != (item.selected == item.correct_answer)):
            raise TutorError("بيانات الإجابات غير متطابقة.")
        item.quote = part
        item.topic = item.topic or f"Page {item.page}"
    if result != score_feedback(result.feedback):
        raise TutorError("الدرجة غير متطابقة مع الإجابات.")
    key = fingerprint(result.model_dump_json().encode("utf-8"))
    ar = any(re.search(r"[ء-ي]", item.question) for item in result.feedback)
    language = "Arabic" if ar else "English"
    return store.record(doc, "import-"+key, result, language, kind="import"), language
