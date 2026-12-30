"""Model adapters. Heavy weights load only when Local is selected."""
# %% Configuration
import os
import re
import unicodedata
from dataclasses import dataclass
from threading import Lock

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv(".env")


class TutorError(ValueError):
    """An expected, safe-to-display error."""


@dataclass
class Engine:
    name: str
    embedding: object
    llm: object = None


def clean_words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", text)
    return re.sub("[إأآ]", "ا", text)


# %% No-key preview and OpenAI
class KeywordEmbedding:
    """One vocabulary per document. A lexical baseline for the offline preview."""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            preprocessor=clean_words, max_features=4096, sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )

    def embed_documents(self, texts):
        return self.vectorizer.fit_transform(texts).toarray()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0]


def preview_engine():
    return Engine("Preview", KeywordEmbedding())


def openai_engine(api_key=None):
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key or not key.strip():
        raise TutorError("Enter your OpenAI API key or select Preview.")
    embedding = OpenAIEmbeddings(
        api_key=key, model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        check_embedding_ctx_length=False, chunk_size=48, max_retries=1, timeout=60,
    )
    llm = ChatOpenAI(
        api_key=key, model=os.getenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini"),
        timeout=90, max_retries=1, use_responses_api=False,
    ).bind(response_format={"type": "json_object"})
    return Engine("OpenAI", embedding, llm)


# %% Sentence Transformers and custom Hugging Face generation
class SentenceEmbedding:
    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts):
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def local_engine(chat_model=None, embedding_model=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    embedding = SentenceEmbedding(embedding_model or os.getenv(
        "HF_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ))
    model_name = chat_model or os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else "auto",
        device_map="auto",
    ).eval()
    generation_lock = Lock()

    def generate_text(prompt):
        messages = [{"role": "user", "content": prompt.to_string()}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
        start = inputs["input_ids"].shape[1]
        with generation_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs, max_new_tokens=700, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        # Return only newly generated tokens. The prompt may contain example JSON.
        return tokenizer.decode(outputs[0, start:], skip_special_tokens=True).strip()

    return Engine("Local", embedding, RunnableLambda(generate_text))
