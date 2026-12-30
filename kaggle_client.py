"""Streamlit side of the training notebook's Bearer-authenticated /generate API."""
import re

import httpx
import numpy as np
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from engines import Engine, TutorError


def base_url(value):
    # A URL copied from the server, never a URL extracted from the PDF or the LLM.
    match = re.fullmatch(
        r"(https://[a-z0-9-]+\.(?:ngrok(?:-free)?\.(?:app|dev|pizza)|ngrok\.io))"
        r"(?:/(?:generate|health|embed)?)?/?", value.strip(), re.I,
    )
    if not match:
        raise TutorError("Paste the HTTPS ngrok URL from your private Kaggle notebook.")
    return match.group(1).lower()


class KaggleClient:
    def __init__(self, url, key):
        self.url = base_url(url)
        key = key.strip()
        if not re.fullmatch(r"[!-~]{24,128}", key):
            raise TutorError("Use your 24–128 character TUTOR_API_KEY. Keep the ngrok authtoken in Kaggle only.")
        self._key = SecretStr(key)
        self.info = {}
        self.progress = None

    def _request(self, route, payload=None, timeout=90):
        headers = {"Authorization": "Bearer " + self._key.get_secret_value(),
                   "ngrok-skip-browser-warning": "1", "Accept": "application/json"}
        try:
            response = httpx.request(
                "GET" if payload is None else "POST", self.url + route,
                json=payload, headers=headers, follow_redirects=False,
                timeout=httpx.Timeout(timeout, connect=12.0),
            )
        except httpx.TimeoutException:
            raise TutorError("Kaggle timed out. Check the notebook and try a shorter question or quiz.") from None
        except httpx.HTTPError:
            raise TutorError("Could not connect. Check the network and the current Kaggle tunnel URL.") from None
        messages = {
            401: "Access denied. Use the same TUTOR_API_KEY as the running notebook.",
            403: "Access denied. Check the ngrok endpoint and access settings.",
            413: "The request is too large. Try a shorter question or fewer quiz items.",
            422: "The notebook rejected this input. Check the notebook version and input length.",
            429: "The GPU or tunnel is busy. Wait for the running request, then try again.",
            503: "The Kaggle model could not finish. Check the notebook output and GPU memory.",
        }
        if response.status_code != 200:
            raise TutorError(messages.get(response.status_code,
                "Tunnel unavailable. Run the Kaggle notebook and reconnect with its current URL."))
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            raise TutorError("The URL did not return tutor JSON. Recheck the notebook link.") from None
        return body

    def health(self):
        info = self._request("/health", timeout=18)
        if (info.get("service") != "ai-tutor-v1" or info.get("dimension") != 384 or
                not all(isinstance(info.get(k), str) and info[k] for k in ("gpu", "model", "embedding"))):
            raise TutorError("This URL is not serving the matching AI Tutor notebook.")
        if info.get("busy"):
            raise TutorError("Kaggle is still processing another request. Try again shortly.")
        self.info = info
        return info

    def embed_documents(self, texts):
        chunks = []
        for start in range(0, len(texts), 32):
            part = texts[start:start + 32]
            result = self._request("/embed", {"texts": part})
            try:
                matrix = np.asarray(result.get("vectors"), dtype=np.float32)
                if matrix.shape != (len(part), 384) or not np.isfinite(matrix).all():
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                raise TutorError("Unexpected vectors. Check the matching Kaggle notebook.") from None
            chunks.append(matrix)
            if self.progress:
                self.progress(start + len(part), len(texts))
        return np.vstack(chunks)

    def embed_query(self, query):
        return self.embed_documents([query])[0]

    def generate_text(self, prompt):
        text = prompt.to_string()
        # Retain the same payload names as the internship's local notebook.
        match = re.match(r"Write exactly (\d+) distinct multiple-choice", text)
        if match:
            budget = min(3200, 250 + int(match[1]) * 385)
        else:
            limits = {"Tutor mode: Brief": 600, "Tutor mode: Standard": 1200,
                      "Tutor mode: Detailed": 2800}
            budget = limits.get(text.partition("\n")[0], 850)
        response = self._request("/generate", {"prompt": text, "max_length": budget}, timeout=260)
        value = response.get("response")
        if not isinstance(value, str) or not value.strip():
            raise TutorError("Empty model response. Check the notebook and retry.")
        return value.strip()

    def engine(self, local_embedding=None):
        return Engine("Kaggle", local_embedding if local_embedding is not None else self,
                      RunnableLambda(self.generate_text))
