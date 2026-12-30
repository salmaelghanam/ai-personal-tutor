"""Student dashboard for local lecture and quiz history."""
from datetime import datetime
from html import escape

import streamlit as st

from engines import TutorError
from study_store import StorageError, import_result


def stamp(value):
    return datetime.fromisoformat(value).astimezone().strftime("%d/%m/%Y  %H:%M")


def pct(value):
    return "—" if value is None else f"{value:.1f}".removesuffix(".0") + "%"


def text(value, cls="copy"):
    st.html(f'<div class="{cls}" dir="auto">{escape(str(value))}</div>')


def headline(docs, totals):
    metrics = [("المحاضرات", len(docs)), ("الاختبارات المحلولة", totals["attempts"]),
               ("الأسئلة المُجاب عنها", totals["questions"]), ("متوسط الدرجات", pct(totals["average"]))]
    cards = "".join(f'<div><span>{label}</span><strong dir="ltr">{value}</strong></div>'
                    for label, value in metrics)
    st.html(f'<div class="dash-title" dir="rtl"><small>STUDENT DASHBOARD</small>'
            f'<h2>تقدّمي في المذاكرة</h2><div class="dash-stats">{cards}</div></div>')
    text("الأرقام لكل المحاضرات المحفوظة. المتوسط بيحسب كل محاولة مرة واحدة، بما فيها الإعادات والنتائج المستوردة.", "facts")


def trend(attempts):
    recent = attempts[-10:]
    bars = []
    for attempt in recent:
        value = attempt.result.percentage
        label = pct(value)
        when = stamp(attempt.when)
        bars.append(f'<div class="grade-bar" title="{when} · {label}">'
                    f'<div class="grade-track"><div style="height:{value}%"><b>{label}</b></div></div>'
                    f'<span>#{attempt.number}</span></div>')
    title = "درجات آخر ١٠ محاولات" if len(attempts) > 10 else "الدرجات حسب المحاولة"
    st.html(f'<div class="dash-trend" dir="rtl"><div class="dash-row"><strong>{title}</strong>'
            f'<span>آخر درجة &nbsp; <b dir="ltr">{pct(attempts[-1].result.percentage)}</b></span></div>'
            f'<div class="chart-scroll"><div class="grade-bars" dir="ltr">{"".join(bars)}</div></div></div>')


def past_result(attempts, doc):
    def name(a):
        kinds = {"quiz": "اختبار", "practice": "اختبار مخصص", "import": "نتيجة مستوردة", "retry": "إعادة"}
        return f"#{a.number}   ·   {stamp(a.when)}   ·   {kinds.get(a.kind, 'اختبار')}   ·   {a.result.score}/{a.result.total}"
    with st.expander("سجل المحاولات والإجابات", key=f"history_{doc}"):
        index = st.selectbox("اختاري المحاولة", list(range(len(attempts)-1, -1, -1)),
                             format_func=lambda i: name(attempts[i]), key=f"past_{doc}_{len(attempts)}")
        record = attempts[index]
        if record.kind == "import":
            text("التاريخ هنا هو وقت استيراد النتيجة.", "facts")
        st.download_button("Results JSON", record.result.model_dump_json(indent=2),
                           f"results-{record.number}.json", "application/json", key=f"past_download_{doc}")
        for i, item in enumerate(record.result.feedback, 1):
            st.divider()
            text(f"{i}. {item.question}", "smalltitle")
            text(("✓  إجابة صحيحة" if item.correct else "✗  إجابة غير صحيحة") + "  ·  " + item.selected)
            if not item.correct:
                text("الإجابة الصحيحة  ·  " + item.correct_answer, "smalltitle")
            text(item.explanation)
            text(f"ص {item.page}  ·  {item.quote}", "quote")


def to_quiz():
    st.session_state.study_tab = "Practice quiz"
    st.session_state.expand_review = True


def import_panel(store, doc, reset_quiz):
    state = st.session_state
    with st.expander("استيراد نتيجة قديمة من Results JSON", key=f"previous_{doc}"):
        text("ارفعي نتيجة سبق تنزيلها من المحاضرة المفتوحة. كل ملف بيتسجل كمحاولة منفصلة بعد مطابقة الدرجة والمقتطفات. ترتيب التدريب القديم مش موجود في الملف.", "facts")
        if state.quiz is not None and state.result is None:
            st.info("خلّصي الاختبار الحالي أو الغيه قبل الاستيراد.")
            return
        data = st.file_uploader("Results JSON", type=["json"], max_upload_size=1,
                                key=f"import_{doc}_{state.attempt}")
        if st.button("حفظ النتيجة", disabled=data is None):
            try:
                progress, language = import_result(store, doc, state.lesson, data.getvalue())
            except (TutorError, StorageError) as exc:
                st.warning(str(exc))
            else:
                reset_quiz()
                state.progress, state.quiz_language, state.notes = progress, language, {}
                state.dashboard_notice = "اتحفظت النتيجة واتحدّثت نقاط المراجعة."
                st.rerun()


def student_dashboard(store, topic_scores, reset_quiz, close_lesson):
    state = st.session_state
    if not state.keep_progress:
        st.info("الحفظ المحلي متوقّف. فعّليه من صفحة البداية علشان تشوفي السجل المحفوظ.")
        return
    try:
        docs, totals = store.overview()
        headline(docs, totals)
        if not docs:
            st.info("لسه مفيش محاضرات محفوظة. افتحي Study وابدئي بمحاضرة أو جرّبي الملف التجريبي.")
            return
        active = state.doc_id
        by_id = {row["id"]: row for row in docs}
        ids = list(by_id)
        initial = ids.index(active) if active in ids else 0
        def label(i):
            row = by_id[i]
            # Distinguish different documents even if their file names match.
            suffix = f"  ·  #{i}" if sum(x["name"] == row["name"] for x in docs) > 1 else ""
            return row["name"] + suffix
        selected = st.selectbox("المحاضرة", ids, index=initial, format_func=label,
                                key=f"dashboard_doc_{active}")
        row = by_id[selected]
        saved = store.load(selected, include_chat=False)
        progress = saved.progress
        groups = progress.topics()
        pending = [g for g in groups if g.pending]
        text(f'عدد الصفحات المقروءة  ·  {row["pages"]}     |     المحاولات  ·  {row["attempts"]}     |     متوسط الدرجات  ·  {pct(row["average"])}', "facts")
        if saved.attempts:
            trend(saved.attempts)
            text("أداؤك حسب الموضوع", "topic-title")
            topic_scores(groups, True)
            text("الجدول بيعرض آخر إجابة لكل نقطة، والرسم بيحتفظ بدرجة كل محاولة زي ما كانت.", "facts")
            if pending:
                text(f"ابدئي بمراجعة {pending[0].name}  ·  عدد النقاط اللي لسه محتاجة تدريب في المحاضرة {sum(len(g.pending) for g in pending)}", "study-tip")
            else:
                text("آخر إجابة لكل نقطة صحيحة. جرّبي اختبار في موضوع جديد.", "study-tip")
        else:
            st.info("مفيش درجات للمحاضرة دي لسه. بعد تسليم أول اختبار هتظهر هنا النتيجة ونقاط المراجعة.")
        if selected == active:
            st.button("افتحي التدريب" if pending else "روحي للاختبارات",
                      on_click=to_quiz, type="primary", icon=":material/school:")
        else:
            text("علشان تكمّلي التدريب، افتحي نفس ملف الـPDF من Study." if active is None else
                 "علشان تكمّلي تدريب المحاضرة دي، اختاري New session وارفعي نفس ملف الـPDF.", "facts")
        if saved.attempts:
            past_result(saved.attempts, selected)
        if selected == active:
            import_panel(store, selected, reset_quiz)
        with st.expander("إدارة السجل المحلي", key=f"manage_{selected}"):
            text("السجل محلي ومتاح لأي حد يقدر يفتح نفس التطبيق. بيحتوي على نتائج وإجابات ومقتطفات من المحاضرة، ومعاها المحادثة لو فعّلتي حفظها. مسح السجل بيشيل بيانات المحاضرة المختارة من قاعدة البيانات وبيقفلها لو مفتوحة. ملف الـPDF الأصلي بيفضل زي ما هو.")
            st.code(str(store.path), language=None)
            confirm = st.checkbox("تأكيد مسح سجل المحاضرة المختارة", key=f"confirm_{selected}")
            if st.button("مسح سجل المحاضرة", disabled=not confirm, key=f"delete_{selected}"):
                store.delete_lecture(selected)
                if selected == active:
                    close_lesson()
                state.dashboard_notice = "اتمسح سجل المحاضرة."
                st.rerun()
    except StorageError as exc:
        st.warning(str(exc))
