# Launch with python -m streamlit run app.py
import base64
import html
import os
import re
import secrets
from pathlib import Path

import streamlit as st

from adaptive import MAX_TARGETS, Progress, explain_mistakes, personalized_quiz
from dashboard import student_dashboard
from study_store import StorageError, StudyStore
from kaggle_client import KaggleClient
from engines import SentenceEmbedding, TutorError, local_engine, openai_engine, preview_engine
from quiz_batches import build_batches, make_plan
from tutor import (MAX_MB, MAX_QUIZ, Quiz, quick_quiz, ask_question, build_lesson, evaluate_answers,
                   generate_quiz, student_json)

BASE = Path(__file__).resolve().parent
SAMPLE = BASE / "examples" / "RAG_Basics.pdf"
st.set_page_config(page_title="AI Personal Tutor", page_icon="📖", layout="wide",
                   initial_sidebar_state="expanded")
st.html("<style>" + (BASE / "style.css").read_text(encoding="utf-8") + "</style>")
store = StudyStore()
state = st.session_state
for key, default in dict(lesson=None, history=[], quiz=None, result=None, attempt=0, quiz_basis=None,
                         progress=Progress(), quiz_targets=(), quiz_language="English",
                         notes={}, before_practice=None, upload_id=0, sample=False, filename="",
                         plan=None, doc_id=None, keep_progress=True, keep_chat=False, storage_warning="",
                         expand_review=False, restored=False, retrying=False).items():
    state.setdefault(key, default)


def icon(svg):
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def safe(text, cls="copy"):
    st.html(f'<div class="{cls}" dir="auto">{html.escape(str(text))}</div>')


def quote(page, text):
    safe(f"Page {page}   ·   {text}", "quote")


def reset_quiz():
    state.plan = None
    state.retrying = False
    state.expand_review = False
    state.quiz_targets = ()
    state.before_practice = None
    state.quiz_basis = None
    state.quiz = None
    state.result = None
    state.attempt += 1


def reset_progress():
    state.doc_id = None
    state.storage_warning = ""
    state.restored = False
    state.progress = Progress()
    state.notes = {}
    state.quiz_language = "English"
    reset_quiz()


def close_lesson():
    state.lesson = None
    state.history = []
    state.upload_id += 1
    state.sample = False
    state.filename = ""
    state.pop("active_gpu", None)
    state.pop("tested", None)
    reset_progress()


@st.cache_resource(show_spinner=False)
def cached_local_engine():
    # Only public model weights go in this shared cache.
    return local_engine()


@st.cache_resource(show_spinner=False)
def cached_encoder():
    # Optional: keep full-document embedding on the Windows machine.
    return SentenceEmbedding(os.getenv("HF_EMBEDDING_MODEL",
                             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))


def make_tutor_key():
    state.kg_key = secrets.token_urlsafe(32)
    state.pop("tested", None)


def show_error(exc):
    if isinstance(exc, TutorError):
        st.warning(str(exc))
    elif isinstance(exc, ImportError):
        st.error("Local models need the packages in requirements-local.txt. Install them and restart.")
    elif mode == "Kaggle":
        st.error("Check the Kaggle server and the PDF. Reconnect if the tunnel has changed.")
    elif mode == "OpenAI":
        st.error("OpenAI request failed. Check your key, model access, quota and connection.")
    elif mode == "Local":
        st.error("Local inference failed. Check the model path, available memory and model access.")
    else:
        st.error("Could not process this file. Try a shorter PDF with selectable text.")


def load_progress(data):
    """The same PDF on this computer resumes the latest graded attempt."""
    if not state.keep_progress:
        return
    try:
        doc = store.open_pdf(data, state.filename, len(state.lesson.pages))
        saved = store.load(doc, include_chat=state.keep_chat)
    except StorageError as exc:
        state.storage_warning = str(exc)
        return
    state.doc_id = doc
    state.progress = saved.progress
    state.history = saved.chat
    state.restored = bool(saved.chat or saved.attempts)
    if saved.attempts:
        last = saved.attempts[-1]
        state.quiz_language = last.language
        if last.language == "Original text" and state.lesson.engine.llm is not None:
            state.quiz_language = "English"
        if last.quiz is not None:
            state.quiz, state.result, state.quiz_targets = last.quiz, last.result, last.targets
        else:
            state.expand_review = True


def record_submission(result, event):
    # A failed disk write should not prevent the student seeing the score.
    if state.doc_id is not None:
        try:
            kind = "retry" if state.retrying else "practice" if state.quiz_targets else "quiz"
            state.progress = store.record(state.doc_id, event, result, state.quiz_language,
                                          state.quiz_targets, state.quiz, kind)
            return
        except StorageError as exc:
            state.storage_warning = str(exc)
            state.doc_id = None
    state.progress.submit(state.progress.last_attempt + 1, result, state.quiz_targets)


def open_lesson(name, data, sample=False):
    meter = None
    client = None
    try:
        with st.spinner("Preparing the document and building the search index…"):
            if mode == "Kaggle":
                client = KaggleClient(k_url, k_key)
                client.health()
                if keep_local:
                    engine = client.engine(cached_encoder())
                else:
                    meter = st.progress(0, text="Extracting PDF text on this computer…")
                    client.progress = lambda done, total: meter.progress(
                        done / total, text=f"Kaggle embeddings · {done} / {total} chunks")
                    engine = client.engine()
            elif mode == "OpenAI":
                engine = openai_engine(api_key)
            elif mode == "Local":
                engine = cached_local_engine()
            else:
                engine = preview_engine()
            lesson = build_lesson(data, engine)
    except Exception as exc:
        show_error(exc)
        return
    finally:
        if client is not None:
            client.progress = None
        if meter is not None:
            meter.empty()
    if client is not None:
        state.active_gpu = client
    state.lesson, state.filename, state.sample = lesson, name, sample
    state.history = []
    reset_progress()
    load_progress(data)
    st.rerun()


with st.sidebar:
    logo = icon('''<svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 40 40" fill="none">
    <rect width="40" height="40" rx="12" fill="#08756b"/>
    <path d="M8 12Q14 11 20 15Q26 11 32 12V28Q26 27 20 31Q14 27 8 28Z M20 15V31"
    stroke="white" stroke-width="2" stroke-linejoin="round"/>
    <path d="M26 3Q27 7 31 8Q27 9 26 13Q25 9 21 8Q25 7 26 3Z" fill="#daf78b"/></svg>''')
    st.html(f'<div class="brand">{logo}AI Personal Tutor</div>')
    api_key = None
    if state.lesson is None:
        mode = st.selectbox("Study mode", ["Kaggle", "Preview", "OpenAI", "Local"],
                            format_func=lambda m: {"Kaggle": "Kaggle GPU · ngrok", "Preview": "Preview · No key",
                            "OpenAI": "OpenAI · API", "Local": "Local · Hugging Face"}[m],
                            on_change=lambda: state.pop("tested", None))
        if mode == "Kaggle":
            k_url = st.text_input("ngrok HTTPS URL", placeholder="https://….ngrok-free.dev",
                                  key="kg_url", on_change=lambda: state.pop("tested", None))
            k_key = st.text_input("TUTOR_API_KEY", type="password", key="kg_key",
                                  help="Use the tutor key from Kaggle Secrets. Never paste your ngrok authtoken here.",
                                  on_change=lambda: state.pop("tested", None))
            with st.expander("First time setup"):
                st.write("Create a tutor key here if needed. Reveal it with the eye icon. "
                         "Save it as TUTOR_API_KEY in Kaggle Secrets and add NGROK_AUTHTOKEN separately. "
                         "Run the private notebook with GPU and Internet enabled.")
                st.button("Create a new tutor key", on_click=make_tutor_key)
            if st.button("Test connection", width="stretch", icon=":material/link:"):
                state.pop("tested", None)
                try:
                    with st.spinner("Checking Kaggle…"):
                        state.tested = KaggleClient(k_url, k_key).health()
                except Exception as exc:
                    show_error(exc)
            if state.get("tested"):
                st.success("Connected · " + state.tested["gpu"])
                safe(state.tested["model"], "facts")
            keep_local = st.checkbox("Compute embeddings locally", value=False,
                                     help="Uses the local Sentence Transformers installation. The LLM still runs on Kaggle.")
            if keep_local:
                st.caption("Only the question, selected excerpts and recent chat go through ngrok to Kaggle.")
            else:
                st.caption("All extracted text goes through ngrok to Kaggle in batches. FAISS and scoring stay on this computer.")
        elif mode == "OpenAI":
            if os.getenv("OPENAI_API_KEY"):
                st.caption("Using the key from your environment.")
            else:
                api_key = st.text_input("OpenAI API key", type="password", key="user_key")
            st.caption("Text from the PDF, questions and recent chat are sent to OpenAI. API charges may apply.")
        elif mode == "Local":
            st.caption("Semantic search and AI answers on this machine. Install local dependencies first. Model downloads can take several GB.")
        else:
            st.caption("Search exact words and practise with fill-in-the-blank questions. Switch modes for AI explanations.")
    else:
        lesson = state.lesson
        mode = lesson.engine.name
        safe(f"●   {mode} mode", "pill")
        if mode == "Kaggle":
            active = state.active_gpu
            safe(active.info["gpu"], "smalltitle")
            safe(active.info["model"], "facts")
            remote_vectors = lesson.engine.embedding is active
            safe("Embeddings on Kaggle" if remote_vectors else "Embeddings on this computer", "facts")
            with st.expander("Reconnect to Kaggle"):
                new_url = st.text_input("New ngrok HTTPS URL", value=active.url,
                                        key=f"newurl_{state.upload_id}")
                new_key = st.text_input("TUTOR_API_KEY", type="password",
                                        key=f"newkey_{state.upload_id}")
                if st.button("Reconnect"):
                    try:
                        fresh = KaggleClient(new_url, new_key)
                        health = fresh.health()
                        if remote_vectors and health["embedding"] != active.info["embedding"]:
                            raise TutorError("The embedding model changed. Start a new session.")
                        lesson.engine = fresh.engine(None if remote_vectors else lesson.engine.embedding)
                        state.active_gpu = fresh
                        st.rerun()
                    except Exception as exc:
                        show_error(exc)
        st.divider()
        safe("Study material", "eyebrow")
        safe(state.filename, "smalltitle")
        safe(f"{len(lesson.pages)} readable pages  ·  {len(lesson.chunks)} chunks", "facts")
        if lesson.skipped:
            st.warning("Skipped pages without text: " + ", ".join(map(str, lesson.skipped)))
        if mode == "Preview":
            st.caption("Keyword search and fill-in-the-blank exercises. Start a new session to use an AI model.")
        with st.expander("View extracted text"):
            num = st.selectbox("PDF page", [p.metadata["page"] for p in lesson.pages])
            page = next(p for p in lesson.pages if p.metadata["page"] == num)
            with st.container(height=265):
                safe(page.page_content)
        if state.sample:
            st.download_button("Download sample PDF", SAMPLE.read_bytes(), SAMPLE.name,
                               mime="application/pdf", width="stretch")
        st.button("New session", icon=":material/add:", on_click=close_lesson, width="stretch")
        st.caption("Closing the PDF keeps saved progress on this device." if state.doc_id is not None
                   else "Progress is temporary for this session.")
        if state.doc_id is not None:
            safe("✓  الحفظ المحلي شغّال", "facts")
            if state.progress.rounds:
                safe(f"المحاولات المحفوظة  ·  {len(state.progress.rounds)}", "facts")
    with st.expander("How it works"):
        st.write("Each PDF page is split into chunks. FAISS retrieves the closest chunks. "
                 "AI modes use these as evidence. Check the quoted source if an answer seems off.")
        st.write("Ask in Arabic or English. In Preview, use words in the document’s language.")


def welcome():
    svg = (BASE / "book.svg").read_text(encoding="utf-8")
    st.html(f'''<div class="banner"><div><div class="eyebrow">AI Personal Tutor</div>
    <strong>Study from your<br>own notes.</strong>
    <p>Ask questions, check the original passages and test what you remember.</p>
    </div>{icon(svg)}</div>''')
    st.subheader("Start a study session", anchor=False)
    if mode == "Kaggle":
        if state.get("tested"):
            st.write("Choose a PDF and select **Start studying**, or try the sample below.")
        else:
            st.write("Run the private Kaggle notebook, paste its URL and tutor key in the sidebar, then use **Test connection**.")
    else:
        st.write("Choose a mode, upload your PDF below and select **Start studying**.")
    with st.container(border=True):
        st.markdown("**Study material**")
        state.keep_progress = st.toggle("Save progress locally  ·  حفظ التقدّم",
                                         value=state.keep_progress, key="local_switch")
        if state.keep_progress:
            state.keep_chat = st.checkbox("Save the last 30 chat turns  ·  حفظ المحادثة",
                                          value=state.keep_chat, key="chat_switch")
            safe("الدرجات والإجابات والمقتطفات بتتحفظ على الجهاز، وممكن لأي حد بيفتح نفس التطبيق يشوف السجل. ارفعي نفس الملف لاسترجاع تقدّمك.", "facts")
        else:
            state.keep_chat = False
            safe("الجلسة دي بدون حفظ أو استرجاع. السجل القديم هيفضل موجود.", "facts")
        upload = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed",
                                  max_upload_size=MAX_MB, key=f"pdf_{state.upload_id}")
        st.caption("Up to 300 pages. Scans need OCR first.")
        if upload and st.button("Start studying", type="primary", width="stretch"):
            open_lesson(upload.name, upload.getvalue())
    with st.container(border=True):
        left, right = st.columns([2.2, 1.1], vertical_alignment="center")
        with left:
            safe("Sample lecture  ·  4 pages", "eyebrow")
            safe("How retrieval-augmented generation works", "smalltitle")
            safe("Chunking, embeddings, vector search and citations", "facts")
        with right:
            if st.button("Try sample PDF", type="primary", icon=":material/arrow_forward:", width="stretch"):
                open_lesson(SAMPLE.name, SAMPLE.read_bytes(), sample=True)


def quiz_from_chat():
    state.quiz_basis = state.history[-1][1]
    state.study_tab = "Practice quiz"


def clear_chat():
    if state.doc_id is not None and state.keep_chat:
        try:
            store.clear_chat(state.doc_id)
        except StorageError as exc:
            state.storage_warning = str(exc)
            return
    state.history = []
    if state.quiz is None:
        state.quiz_basis = None


def is_arabic(text):
    return bool(re.search(r"[\u0600-\u06ff]", text))


def show_reply(reply, preview):
    if preview or not reply.sources:
        safe(reply.answer, "copy tutor-answer")
        return
    arabic = is_arabic(reply.answer)
    if reply.focus == "":
        st.caption("الشرح مبني على مقاطع مختارة من المحاضرة." if arabic else
                   "Based on selected passages from the lecture.")
    safe(reply.answer, "copy tutor-answer")
    if reply.example:
        with st.container(border=True):
            safe("مثال تطبيقي" if arabic else "Worked example", "smalltitle")
            safe(reply.example.explanation, "copy tutor-answer")
            with st.expander(f"Example source  ·  p. {reply.example.source.page}"):
                quote(reply.example.source.page, reply.example.source.quote)
    pages = sorted({s.page for s in reply.sources})
    with st.expander("Sources  ·  " + ", ".join(f"p. {p}" for p in pages)):
        for page, excerpt in dict.fromkeys((s.page, s.quote) for s in reply.sources):
            quote(page, excerpt)


def chat():
    preview = mode == "Preview"
    depth = None
    if mode == "Kaggle":
        labels = {"Brief": "مختصر", "Standard": "متوازن", "Detailed": "بالتفصيل"}
        depth = st.radio("Answer length  ·  طول الرد", list(labels), index=2,
                         format_func=lambda x: f"{x}  ·  {labels[x]}",
                         horizontal=True, key="answer_depth")
    if not state.history:
        st.subheader("Search your notes" if preview else "Ask your tutor", anchor=False)
        if preview:
            st.caption("Preview shows matching sentences in the source language.")
        else:
            st.caption("Ask in English or Arabic. Follow-up questions use the last three turns.")
    else:
        st.button("Clear chat", icon=":material/delete_sweep:", on_click=clear_chat)
        for question, reply in state.history:
            with st.chat_message("user", avatar=":material/person:"):
                safe(question)
            with st.chat_message("assistant", avatar=":material/school:"):
                show_reply(reply, preview)
        last = state.history[-1][1]
        if not preview and last.sources and state.quiz is None and state.plan is None:
            label = "اختبرني في الشرح ده" if is_arabic(last.answer) else "Quiz me on this explanation"
            st.button(label, icon=":material/quiz:", on_click=quiz_from_chat)
    overview = False
    query = None
    if not state.history:
        first, second = st.columns(2)
        english = "Explain the main ideas" if depth == "Detailed" else "Summarize the main ideas"
        arabic = "اشرح المحاضرة بالتفصيل" if depth == "Detailed" else "لخّص المحاضرة بالعربي"
        if first.button("Show key passages" if preview else english,
                        icon=":material/notes:", width="stretch"):
            overview = True
            query = "Show key passages." if preview else english + " of the lecture."
        if not preview and not state.sample and second.button(arabic, width="stretch"):
            overview = True
            query = arabic
        if state.sample and second.button("What is an embedding?", icon=":material/search:", width="stretch"):
            query = "What is an embedding?"
    with st.container():
        entered = st.chat_input("Ask about this PDF…  /  اسأل عن المحاضرة", max_chars=1000)
    if entered:
        query = entered
        overview = False
    if query:
        try:
            with st.spinner("Kaggle is reading the selected passages and checking the reply…" if mode == "Kaggle" else "Reading the relevant passages…"):
                reply = ask_question(query, lesson, state.history, overview=overview, depth=depth)
            state.history = (state.history + [(query, reply)])[-30:]
            if state.doc_id is not None and state.keep_chat:
                try:
                    store.save_chat(state.doc_id, query, reply)
                except StorageError as exc:
                    state.storage_warning = str(exc)
        except Exception as exc:
            show_error(exc)
        else:
            st.rerun()


def open_quiz(quiz, language):
    state.plan = None
    state.quiz = quiz
    state.retrying = False
    state.quiz_language = language
    state.quiz_targets = ()
    state.attempt += 1
    st.rerun()


def run_plan(plan):
    state.plan = plan
    bar = st.progress(0)
    def update(done, total, stage):
        bar.progress(done / total, text=f"{done} / {total}  ·  {stage}")
    try:
        with st.spinner("Kaggle · Preparing quiz…", show_time=True):
            quiz = build_batches(plan, lesson.engine.llm, update)
    except Exception as exc:
        if not plan.ready:
            state.plan = None
            show_error(exc)
            return
        plan.message = (str(exc) if isinstance(exc, TutorError) else
                        "Generation stopped. Check your Kaggle connection.")
        st.rerun()
    else:
        open_quiz(quiz, plan.language)
    finally:
        bar.empty()


def pending_quiz(plan):
    n = len(plan.ready)
    ar = plan.language == "Arabic"
    st.progress(n / plan.total, text=f"{n} / {plan.total}  ·  " + ("أسئلة مؤكدة" if ar else "Verified questions"))
    if plan.message:
        st.warning(plan.message)
    st.caption("الأسئلة الجاهزة محفوظة مؤقتًا في الجلسة دي لحد ما تبدئي الاختبار أو تلغيه." if ar else
               "The verified questions are held in this session until you start or discard the set.")
    a, b, c = st.columns([1.3, 1.3, 1])
    if a.button("كمّلي التوليد" if ar else "Continue generation", type="primary",
                disabled=not plan.remaining(), key="fill_quiz", width="stretch"):
        run_plan(plan)
    if b.button(f"ابدئي بـ {n} سؤال" if ar else f"Use {n} now", disabled=not n,
                key="use_partial", width="stretch"):
        open_quiz(Quiz(questions=plan.ready), plan.language)
    c.button("إلغاء" if ar else "Discard", on_click=reset_quiz, key="drop_plan", width="stretch")


def create_quiz():
    preview = mode == "Preview"
    st.subheader("Build a practice quiz", anchor=False)
    if state.plan is not None:
        pending_quiz(state.plan)
        return
    basis = state.quiz_basis
    if basis is not None:
        arabic = is_arabic(basis.answer)
        st.info("الأسئلة هتكون من المقاطع اللي اتبنى عليها الشرح." if arabic else
                "Questions will use only the cited passages from your explanation and example.")
        if basis.focus:
            safe(basis.focus[:150], "facts")
        st.button("Choose another topic", on_click=reset_quiz)
    instant = preview
    if mode == "Kaggle":
        instant = st.checkbox("Instant practice · أكمل الفراغ من نص الملف", value=False,
                              key=f"instant_{state.attempt}")
        if instant:
            st.caption("أسئلة اختيار من متعدد بلغة الملف، من غير انتظار Kaggle. اكتبي الموضوع بنفس لغة الملف.")
        else:
            st.caption(f"1–{MAX_QUIZ} questions · بنقسّم الأسئلة على دفعات ونراجع كل إجابة مع مصدرها.")
    else:
        st.caption("Fill in the missing word using the original sentence." if preview
                   else "Each question has one correct answer and supporting evidence.")
    ceiling = MAX_QUIZ if mode in ("Preview", "Kaggle") else 8
    with st.form("create_linked_quiz" if basis else "create_quiz"):
        topic = "" if basis else st.text_input("Topic (optional)", placeholder="Leave blank for a mix of topics", max_chars=150)
        cols = st.columns(2)
        count = cols[0].number_input("Questions", min_value=1, max_value=ceiling, value=1 if mode == "Local" else 3)
        language = cols[1].selectbox("Quiz language", ["Original text"] if instant else ["English", "Arabic"],
                                     index=1 if not instant and basis and is_arabic(basis.answer) else 0,
                                     disabled=instant)
        submit = st.form_submit_button("Generate quiz", type="primary")
    if not submit:
        return
    try:
        if mode == "Kaggle" and not instant:
            with st.spinner("Selecting passages…"):
                plan = make_plan(lesson, count, topic, language, basis)
            run_plan(plan)
            return
        with st.spinner("Preparing questions and checking the answer key…", show_time=True):
            if instant:
                quiz = quick_quiz(lesson, count, topic, based_on=basis)
                if mode == "Kaggle":
                    language = "Arabic" if is_arabic(quiz.questions[0].question) else "English"
            else:
                quiz = generate_quiz(lesson, count, topic, language, based_on=basis)
    except Exception as exc:
        show_error(exc)
    else:
        open_quiz(quiz, language)


def take_quiz():
    quiz = state.quiz
    if state.get("event_attempt") != state.attempt:
        state.event_attempt = state.attempt
        state.event_id = secrets.token_hex(16)
    if state.quiz_targets:
        st.subheader("اختبار مخصص" if state.quiz_language == "Arabic" else "Personalized quiz", anchor=False)
    else:
        st.subheader("Complete the sentence" if all(q.cloze for q in quiz.questions) else "Choose one answer", anchor=False)
    total = len(quiz.questions)
    st.caption(f"{total} question{'s' if total != 1 else ''}  ·  You can refer back to the tutor at any time.")
    if state.quiz_targets and any(q.cloze for q in quiz.questions):
        st.info("تعذّر تأكيد الأسئلة المولّدة. اختاري الكلمة الناقصة من كل اقتباس بلغة الملف الأصلية."
                if state.quiz_language == "Arabic" else
                "The generated set could not be verified. Complete the exact excerpts in the PDF’s language.")
    elif mode == "Local" and any(q.cloze for q in quiz.questions):
        st.info("Some questions use blanks to preserve the exact wording of the source. Choose the missing word.")
    with st.form(f"attempt_{state.attempt}"):
        given = []
        for i, q in enumerate(quiz.questions, 1):
            safe(f"{i}.  {q.question}", "smalltitle")
            given.append(st.radio(f"Answer {i}", q.options, index=None,
                                  key=f"choice_{state.attempt}_{i}", label_visibility="collapsed"))
        if st.form_submit_button("Submit answers", type="primary"):
            try:
                result = evaluate_answers(quiz, given)
                record_submission(result, state.event_id)
                state.result = result
                state.before_practice = None
                state.notes = {}
            except TutorError as exc:
                st.warning(str(exc))
            else:
                st.rerun()
    a, b = st.columns(2)
    a.download_button("Questions JSON", student_json(quiz), "questions.json", "application/json")
    b.button("Discard quiz", on_click=discard_quiz)


def retry():
    state.retrying = True
    state.result = None
    state.attempt += 1


# %% Adaptive learning
def topic_scores(groups, ar):
    """Render only escaped labels. Numerical progress is computed by Python."""
    rows = []
    for group in groups:
        pct = group.percentage
        if not group.pending:
            tone, label = "clear", ("صح" if ar else "Correct") if group.total == 1 else (
                "ممتاز" if ar else "Excellent")
        elif pct >= 60:
            tone, label = "some", "جيد" if ar else "Good"
        else:
            tone, label = "review", "محتاج مراجعة" if ar else "Needs review"
        name = group.name
        if ar and re.fullmatch(r"Page \d+", name):
            name = name.replace("Page ", "صفحة ")
        rows.append(f'''<tr class="topic-{tone}">
          <th scope="row"><bdi>{html.escape(name)}</bdi></th>
          <td><bdi dir="ltr">{group.correct} / {group.total}</bdi></td>
          <td><div class="topic-meter"><span dir="ltr">{pct:g}%</span>
          <div aria-hidden="true"><i style="width:{pct}%"></i></div></div></td>
          <td><span class="topic-status">{label}</span></td></tr>''')
    headings = ["الموضوع", "صح", "النسبة", "الأداء"] if ar else ["Topic", "Correct", "Score", "Progress"]
    heads = "".join(f'<th scope="col">{h}</th>' for h in headings)
    direction = "rtl" if ar else "ltr"
    st.html(f'<div class="topic-scroll"><table class="topics" dir="{direction}">'
            f'<thead><tr>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def show_notes(targets, notes, ar):
    for index, note in zip(targets, notes):
        point = state.progress.points[index].latest
        with st.container(border=True):
            safe(point.topic + "  ·  " + (f"ص {point.page}" if ar else f"p. {point.page}"), "smalltitle")
            safe(point.question)
            safe(("اختيارك  ·  " if ar else "You chose  ·  ") + point.selected, "facts")
            safe(("الإجابة الصحيحة  ·  " if ar else "Correct answer  ·  ") + point.correct_answer, "smalltitle")
            safe(note.explanation, "copy tutor-answer")
            if note.tip:
                safe(("افتكر  ·  " if ar else "Remember  ·  ") + note.tip, "study-tip")
            with st.expander("النص من المحاضرة" if ar else "Original passage"):
                quote(point.page, point.quote)


def start_personalized(targets):
    # Do not touch the current quiz until the new one passes both checks.
    quiz = personalized_quiz(lesson, state.progress, targets, state.quiz_language)
    state.before_practice = (state.quiz, state.result, state.quiz_targets)
    state.retrying = False
    state.quiz, state.result, state.quiz_targets = quiz, None, targets
    state.attempt += 1


def discard_quiz():
    if state.before_practice is not None:
        state.quiz, state.result, state.quiz_targets = state.before_practice
        state.before_practice = None
        state.attempt += 1
    else:
        reset_quiz()


def adaptive_panel():
    progress = state.progress
    ar = state.quiz_language == "Arabic"
    groups = progress.topics()
    pending = [g for g in groups if g.pending]
    count = sum(len(g.pending) for g in pending)
    safe("Adaptive learning", "eyebrow")
    safe("أداؤك حسب الموضوع" if ar else "Your progress by topic", "topic-title")
    if progress.improved:
        n = progress.improved
        safe((f"نقاط صحّحتها في آخر محاولة  ·  {n}" if ar else
              f"Points corrected on the last attempt  ·  {n}"), "study-tip")
    topic_scores(groups, ar)
    safe(("آخر إجابة لكل نقطة في المحاضرة دي. السؤال البديل بيحدّث نفس النقطة، والدرجة الأصلية محفوظة."
          if ar else "Latest answer per point for this PDF. A follow-up updates the same point. "
                     "Your original quiz scores stay unchanged."), "facts")
    if len(progress.rounds) > 1:
        with st.expander("درجات المحاولات السابقة" if ar else "Previous scores"):
            for number, score in reversed(list(enumerate(progress.rounds[:-1], 1))):
                name = f"محاولة {number}" if ar else f"Attempt {number}"
                safe(f"{name}  ·  {score.score}/{score.total}  ·  {score.percentage:g}%")
    if not count:
        st.success("كل النقاط اللي اتجرّبت إجابتها صح دلوقتي. جرّبي موضوع جديد." if ar else
                   "All tested points are now correct. Try a quiz on a new topic.")
        return
    if mode == "Preview":
        st.info("Preview groups results by page. Switch to an AI mode for guided review and new questions.")
        return
    st.divider()
    limit = 1 if mode == "Local" else MAX_TARGETS
    focus = None
    topic_col, count_col = (st.columns(2) if len(pending) > 1 and limit > 1 else (st, st))
    if len(pending) > 1:
        names = [g.name for g in pending]
        all_label = "ابدأ بالأضعف" if ar else "Weakest topics first"
        i = topic_col.selectbox("موضوع المراجعة" if ar else "Review topic", range(len(names)+1),
                         format_func=lambda i: names[i-1] if i else all_label,
                         key=f"focus_{state.attempt}")
        focus = names[i-1] if i else None
    targets = progress.plan(focus, limit)
    if len(targets) > 1:
        size = count_col.number_input("عدد النقاط للمراجعة والاختبار" if ar else "Points to review and practise",
                               min_value=1, max_value=len(targets), value=len(targets),
                               key=f"size_{state.attempt}_{len(targets)}")
        targets = targets[:size]
    chosen = list(dict.fromkeys(progress.points[i].latest.topic for i in targets))
    safe(("هنراجع دلوقتي  ·  " if ar else "Up next  ·  ") + "  ·  ".join(chosen), "smalltitle")
    if count == 1:
        safe("هنراجع النقطة دي بسؤال جديد من نفس المصدر." if ar else
             "Practise this point with one new question from the same passage.", "facts")
    else:
        safe((f"نقاط المراجعة المختارة  ·  {len(targets)} من {count}. لكل نقطة سؤال جديد من نفس المصدر."
              if ar else f"Reviewing {len(targets)} of {count} missed points. One new question per point "
                         "from the same evidence."), "facts")
    if mode in ("Kaggle", "OpenAI"):
        safe((f"طلب الشرح بيبعت اختيارك والسؤال والإجابة والمقتطف إلى {mode}."
              if ar else f"Requesting an explanation sends your selection, the question, "
                         f"the answer and the excerpt to {mode}."), "facts")
    key = (targets, state.quiz_language)
    a, b = st.columns(2)
    explain = a.button("اشرح نقاط ضعفي" if ar else "Explain my weak topics",
                       icon=":material/school:", width="stretch")
    practice = b.button("اختبار مخصص" if ar else "Generate personalized quiz", type="primary",
                        icon=":material/quiz:", width="stretch")
    if explain and key not in state.notes:
        try:
            with st.spinner("بنراجع الأخطاء من المحاضرة…" if ar else "Reviewing the cited passages…"):
                state.notes[key] = explain_mistakes(lesson, progress, targets, state.quiz_language)
        except Exception as exc:
            show_error(exc)
    if practice:
        try:
            with st.spinner("بنحضّر أسئلة جديدة وبنراجع إجاباتها…" if ar else "Writing and checking new questions…"):
                start_personalized(targets)
        except Exception as exc:
            show_error(exc)
        else:
            st.rerun()
    if key in state.notes:
        show_notes(targets, state.notes[key], ar)


def review():
    result = state.result
    st.html(f'<div class="result"><div>Quiz score<br>{result.score} of {result.total} correct</div>'
            f'<b>{result.percentage:g}%</b></div>')
    a, b, c = st.columns(3)
    a.button("Try again", on_click=retry, width="stretch")
    b.button("New quiz", on_click=reset_quiz, width="stretch")
    c.download_button("Results JSON", result.model_dump_json(indent=2),
                      "results.json", "application/json", width="stretch")
    with st.container(border=True):
        adaptive_panel()
    st.subheader("مراجعة الإجابات" if state.quiz_language == "Arabic" else "Answer review", anchor=False)
    for i, item in enumerate(result.feedback, 1):
        with st.container(border=True):
            safe(item.topic, "facts")
            safe(f"{i}.  {item.question}", "smalltitle")
            if item.correct:
                st.success("Correct")
            else:
                st.error("Incorrect")
                safe(f"Your answer  ·  {item.selected}")
            safe(f"Correct answer  ·  {item.correct_answer}", "smalltitle")
            safe(item.explanation)
            quote(item.page, item.quote)


if state.get("dashboard_notice"):
    st.toast(state.pop("dashboard_notice"), icon="✅", duration="long")
if state.storage_warning:
    st.warning(state.storage_warning + " بعض التغييرات ممكن متكونش اتحفظت. نزّلي Results JSON قبل الإغلاق.")
if state.lesson is None:
    home_tab, dashboard_tab = st.tabs(["Study", "Student dashboard"], key="home_view", on_change="rerun")
    with home_tab:
        welcome()
else:
    safe("Study session", "eyebrow")
    safe(Path(state.filename).stem.replace("_", " "), "filetitle")
    tutor_tab, quiz_tab, dashboard_tab = st.tabs(
        ["Tutor chat", "Practice quiz", "Student dashboard"], key="study_tab", on_change="rerun")
    with tutor_tab:
        if state.restored:
            safe("رجعنا تقدّمك المحفوظ. افتحي Practice quiz للتدريب أو Student dashboard لمتابعة الدرجات.", "study-tip")
        chat()
    with quiz_tab:
        if state.result is not None:
            review()
        elif state.quiz is not None:
            take_quiz()
        else:
            create_quiz()
            if state.progress.rounds and state.plan is None:
                with st.expander("Adaptive learning  ·  مراجعة نقاط الضعف", expanded=state.expand_review):
                    adaptive_panel()


if dashboard_tab.open:
    with dashboard_tab:
        student_dashboard(store, topic_scores, reset_quiz, close_lesson)
