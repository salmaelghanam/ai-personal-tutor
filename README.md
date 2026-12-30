# 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (June–July) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

## 👤 Participant

| Field            | Value                                |
| ---------------- | ------------------------------------ |
| Full Name        | Salma Elghanam                       |
| Project Name     | AI Personal Tutor                    |
| GitHub Username  | [salmaelghanam](https://github.com/salmaelghanam) |
| Challenge Batch  | June–July 2026                       |
| Training Program | Large Language Models (LLMs) Program |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)                         |

---

# 📖 Project Overview

**AI Personal Tutor** is a study assistant for your own lecture notes. You upload a PDF, ask questions in English or Arabic, get answers backed by quotes and page numbers, take multiple-choice quizzes on the material, and review the points you got wrong.

## The problem

A general chatbot answers from what it learned during training. It may not match your lecture, it may invent facts, and it rarely shows where an answer came from. A student also needs a way to check what they actually remember.

## The idea: Retrieval-Augmented Generation (RAG)

Instead of asking the model to answer from memory, the app first **finds the relevant parts of your PDF**, then asks the model to answer **using only those parts**. Changing the lecture changes what the tutor knows, with no model training.

## Key terms in plain language

| Term | Meaning |
| ---- | ------- |
| **LLM** | Large Language Model: the AI that writes text. |
| **RAG** | Search the document first, then generate an answer from what was found. |
| **Chunk** | A small piece of the document. Long pages are split so search can be precise. |
| **Overlap** | Text repeated between neighbouring chunks so ideas are not cut in half. |
| **Embedding** | A list of numbers that represents the meaning of a text. |
| **FAISS** | A library that finds the stored embeddings closest to the question's embedding. |
| **Cosine similarity** | A measure of how close two embeddings point in direction. |
| **Prompt** | The instructions and text sent to the model. |
| **Output parser** | Code that turns the model's text into structured data and rejects bad formats. |
| **Memory** | Recent questions and answers, sent with a new question so follow-ups make sense. |
| **GPU** | Hardware that runs the model much faster than a normal processor. |
| **ngrok** | A tunnel that gives the Kaggle server a temporary public HTTPS address. |

## How it works, step by step

```
PDF ─► extract text ─► split into chunks ─► embeddings ─► FAISS index

Question ─► embedding ─► closest chunks ─► prompt ─► LLM ─► output parser
                                                              │
                                         answer + quotes + page numbers ◄─ source check
```

1. **Read the PDF.** PyMuPDF extracts text page by page and keeps each page number. Arabic PDFs get special handling so that word order and letter forms stay readable.
2. **Split.** LangChain's `RecursiveCharacterTextSplitter` creates chunks: 900 characters with 120 overlap, or token-based sizes (up to 256 tokens) when a local embedding model is used.
3. **Index.** Each chunk becomes an embedding. Vectors are normalised and stored in a FAISS `IndexFlatIP`, so the inner product equals cosine similarity.
4. **Retrieve.** For a specific question the app takes the closest 4 chunks (8 for a detailed answer). For "summarise the lecture" it picks passages spread across different pages.
5. **Generate.** A LangChain chain runs `prompt → model → parser`.
6. **Verify.** In Brief and Standard answers, every quote must appear word for word in the retrieved text. In Detailed answers, each idea must point to a real passage ID, and the app attaches the original text itself.
7. **Show or decline.** If the output cannot be verified after a second attempt, the tutor says it could not find enough evidence.

## Architecture (Kaggle mode)

```
Your computer                                 Kaggle notebook (GPU)
─────────────────────────────                 ──────────────────────────
Streamlit interface                           FastAPI + Uvicorn
PDF reading, FAISS search    ── HTTPS ──►     Qwen3-4B-Instruct (answers)
Grading, progress database      (ngrok)       multilingual MiniLM (embeddings)
```

| Route | Input | Output |
| ----- | ----- | ------ |
| `GET /health` | tutor key | GPU name, model names, busy state |
| `POST /embed` | list of texts (up to 32) | one vector per text |
| `POST /generate` | prompt and maximum length | the model's reply |

---

# ✨ Features

### Four study modes

| Mode | What answers | What you need | Quiz size |
| ---- | ------------ | ------------- | --------- |
| **Kaggle GPU** (main) | Qwen3-4B on a Kaggle GPU | Kaggle and ngrok accounts | 1–20 |
| **Preview** | No AI model: keyword (TF-IDF) search | Nothing | 1–20 |
| **OpenAI** | OpenAI API | API key (paid) | 1–8 |
| **Local** | A Hugging Face model on your computer | Extra packages and several GB | 1–8 |

### Tutor chat
* Ask in English or Arabic.
* In Kaggle mode, choose **Brief**, **Standard** or **Detailed**. Phrases such as "in detail" or «باختصار» override the choice for that question.
* Detailed answers are organised into numbered ideas, with a worked example when the material supports one.
* Follow-ups such as "explain it more" stay on the previous topic. The last three turns are used as memory.
* Sources can be opened to read the exact quote and page.

### Practice quiz
* Multiple-choice questions on a chosen topic or the whole lecture.
* A quiz can be built from the explanation you just read.
* In AI modes, the model writes a question, then solves it again **without seeing the answer key**. Disagreements are rejected.
* In Kaggle mode, questions are produced in batches of 5. If some fail, you can continue or use the verified ones.
* Preview mode (and an instant option in Kaggle mode) creates fill-in-the-blank questions directly from the text.
* Grading is plain Python. The model cannot change your score.

### Adaptive learning
* Results are grouped by topic, weakest first.
* **Explain my weak topics** compares your wrong choice with the correct one.
* **Generate personalized quiz** writes new questions for up to 4 missed points. If generation cannot be verified, it falls back to fill-in-the-blank.

### Student dashboard
* Saved lectures, attempts, answered questions, average score and a score trend.
* Past answers, result download and import, and deletion of a lecture's history.

### Saving and privacy
* Progress is saved in a local SQLite database at `~/.ai_personal_tutor/progress.sqlite3`. This is on by default and can be turned off.
* Chat saving (last 30 turns) is off by default.
* A lecture is recognised by a SHA-256 fingerprint of the file, so renaming it keeps its history.
* Anyone who can open the app on the same computer can see the saved history.

### What leaves your computer

| Setting | Sent out |
| ------- | -------- |
| Kaggle (default) | All extracted text (for embeddings), then questions, selected passages and recent chat |
| Kaggle + **Compute embeddings locally** | Only questions, selected passages and recent chat |
| OpenAI | PDF text, questions and recent chat |
| Preview / Local | Your study content stays on your computer |

The Kaggle server rejects requests without the tutor key. Only upload material you are allowed to share.

---

# 🛠️ Technologies Used

| Tool | Used for |
| ---- | -------- |
| Python 3.11 / 3.12 | Main language |
| Streamlit | Web interface |
| PyMuPDF | PDF text extraction |
| LangChain | Text splitting, prompts, chains, output parsers |
| Pydantic | Checking the structure of model output |
| FAISS, NumPy | Vector search |
| scikit-learn | TF-IDF search in Preview mode |
| Transformers, PyTorch | Running language models |
| Sentence Transformers | Local embeddings |
| FastAPI, Uvicorn, pyngrok | Model server and tunnel on Kaggle |
| HTTPX | Communication with the server |
| SQLite | Saving progress |

**Models:** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Kaggle), Qwen2.5-1.5B-Instruct (local default), [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (embeddings).

## Project structure

```
├── app.py                  Streamlit interface
├── tutor.py                PDF processing, retrieval, answers, quizzes, grading
├── engines.py              Preview, OpenAI and Local model setup
├── kaggle_client.py        Connects the app to the Kaggle server
├── gpu_server.py           Server code (same classes and functions as the notebook)
├── Kaggle_GPU_Tutor.ipynb  Notebook to run on Kaggle
├── quiz_batches.py         Batched quiz generation and checking
├── adaptive.py             Weak-topic tracking, review and practice
├── study_store.py          SQLite storage
├── dashboard.py            Student dashboard
├── style.css, book.svg     Design
├── .streamlit/config.toml  Theme and upload limit
├── examples/               Sample lecture (RAG_Basics.pdf)
├── tests/                  Automated tests
├── screenshots/            Images used in this README
├── run_kaggle_windows.bat  One-click start on Windows
├── START_HERE.txt          Short Arabic start guide
└── requirements*.txt       Dependencies
```

---

# ⚙️ Installation

## 1. The app (your computer)

Install 64-bit Python 3.12 or 3.11, then download this repository.

**Windows:** double-click `run_kaggle_windows.bat`.

**Manual (Windows PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

To try it with no accounts, choose **Preview · No key**, then **Try sample PDF**.

## 2. The model server (Kaggle)

1. In the app, choose **Kaggle GPU · ngrok**, open **First time setup** and click **Create a new tutor key**. Keep it private.
2. On [Kaggle](https://www.kaggle.com/code), import `Kaggle_GPU_Tutor.ipynb` as a private notebook.
3. Enable **GPU** and **Internet**.
4. In **Add-ons → Secrets**, add and enable:

| Secret | Value |
| ------ | ----- |
| `NGROK_AUTHTOKEN` | From your [ngrok dashboard](https://dashboard.ngrok.com/get-started/your-authtoken) |
| `TUTOR_API_KEY` | The key created in step 1 |

5. Click **Run All** and wait for **Tutor ready**.
6. Paste the HTTPS link into the app, then click **Test connection**.
7. When finished, run `stop_tutor()` in Kaggle and stop the session.

## Optional modes

* **Local models or local embeddings:** `pip install -r requirements-local.txt`
* **OpenAI:** copy `.env.example` to `.env` and add your key. Never upload `.env`.

## Troubleshooting

| Problem | Fix |
| ------- | --- |
| GPU unavailable | Select a GPU in the session settings and check your quota. |
| Secret not found | Check both names and that notebook access is enabled. |
| Access denied | Use the same `TUTOR_API_KEY` in the app and Kaggle. |
| Timeout or tunnel unavailable | Check the notebook is running and use **Reconnect** with the new link. |
| GPU out of memory | Set `CHAT_ID` to `Qwen/Qwen2.5-1.5B-Instruct` and restart. |
| No readable text | Scanned PDFs need OCR first. |

---

# 🚀 Usage

1. Choose a study mode.
2. Upload a PDF (up to 20 MB, 300 pages, 2,500 chunks) and click **Start studying**.
3. **Tutor chat:** ask a question or summarise the lecture. Open **Sources** to check the answer.
4. **Practice quiz:** choose a topic, number of questions and language, then **Submit answers**.
5. Review mistakes in **Adaptive learning**.
6. Follow your progress in **Student dashboard**.
7. Upload the same file later to resume.

---

# 📸 Demo

Screenshots from **Kaggle GPU mode** (Qwen3-4B on a Tesla T4) using a 47-page lecture.

**Start a study session**
![Start a study session](screenshots/01_home.png)

**Connected to the Kaggle GPU**
![Connected to the Kaggle GPU](screenshots/02_connected.png)

**Detailed explanation with page numbers**
![Detailed explanation with page numbers](screenshots/03_explanation.png)

**Worked example and sources**
![Worked example and sources](screenshots/04_example_sources.png)

**Quiz setup**
![Quiz setup](screenshots/05_quiz_setup.png)

**Generated quiz**
![Generated quiz](screenshots/06_quiz.png)

**Explaining weak topics**
![Explaining weak topics](screenshots/07_weak_topics.png)

**Progress by topic**
![Progress by topic](screenshots/08_progress.png)

**Student dashboard**
![Student dashboard](screenshots/09_dashboard.png)

---

# 📈 Results

* A complete flow: upload → ask → quiz → grade → review → track progress.
* **26 automated tests pass** (Python 3.12). They cover PDF handling, retrieval, quote checks, quiz validation, grading, and the client–server protocol. They use stand-in models, so no GPU or API key is needed.

```bash
pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

## Design decisions

| Challenge | Solution |
| --------- | -------- |
| Arabic PDF text can come out in the wrong order | Separate extraction path and letter normalisation |
| A model may invent a quote or page number | Quotes are matched against the PDF, and pages come from the PDF |
| Small models may return broken JSON | Schema validation, a retry and safe fallbacks |
| A generated answer key may be wrong | A second solve without the key |
| Large quizzes are unreliable in one request | Batches of 5 that keep the verified questions |

## Limitations

* A real quote does not prove that the explanation interprets it correctly. Check important answers against the source.
* The quiz checker is the same model that wrote the question, so it can repeat a mistake.
* No OCR for scanned pages or images.
* The Kaggle link is temporary and the server handles one request at a time.
* The automated tests do not directly cover the adaptive, batch quiz, storage or dashboard modules.
* Model quality and speed have not been formally evaluated.

---

# 🔮 Future Improvements

* OCR support for scanned lectures.
* An evaluation set to measure retrieval and answer accuracy.
* Tests for the adaptive, storage and dashboard modules.
* A relevance threshold and reranking to improve retrieval.
* Separate student accounts.
* Studying several PDFs at once.

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
