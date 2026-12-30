"""Kaggle-side code. The same functions are embedded in the standalone notebook."""
# %% Server imports
import hmac
import logging
import socket
import threading
import time
from contextlib import contextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
import uvicorn

CHAT_ID = "Qwen/Qwen3-4B-Instruct-2507"
ENCODER_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# %% Inference
class TutorModels:
    def __init__(self, chat_id=CHAT_ID, encoder_id=ENCODER_ID, device="cuda:0"):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        self.device = torch.device(device)
        on_gpu = self.device.type == "cuda"
        if on_gpu and not torch.cuda.is_available():
            raise RuntimeError("Enable a Kaggle GPU accelerator and restart the notebook session.")
        self.gpu = torch.cuda.get_device_name(self.device) if on_gpu else "CPU test"
        self.chat_id = chat_id
        self.encoder_id = encoder_id
        self.tokenizer = AutoTokenizer.from_pretrained(chat_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            chat_id, torch_dtype=torch.float16 if on_gpu else "auto",
            device_map={"": str(self.device)}, low_cpu_mem_usage=True,
        ).eval()
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(encoder_id, use_fast=True)
        self.encoder = AutoModel.from_pretrained(encoder_id).to(self.device).eval()
        self.dimension = self.encoder.config.hidden_size

    def generate_text(self, prompt, max_length):
        import torch
        turns = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.device)
        start = inputs["input_ids"].shape[1]
        if start > 12288:
            raise HTTPException(413, "Prompt too long")
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs, max_new_tokens=max_length, do_sample=False, use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(tokens[0, start:], skip_special_tokens=True).strip()

    def embed(self, texts):
        """Mean pooling with masks. Split long passages into overlapping windows."""
        import torch
        import torch.nn.functional as F
        encoded = self.encoder_tokenizer(
            texts, padding=True, truncation=True, max_length=128, stride=16,
            return_overflowing_tokens=True, return_tensors="pt",
        )
        owners = encoded.pop("overflow_to_sample_mapping")
        vectors = torch.zeros(len(texts), self.dimension)
        with torch.inference_mode():
            for start in range(0, len(owners), 32):
                batch = {k: v[start:start + 32].to(self.device) for k, v in encoded.items()}
                hidden = self.encoder(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                vectors.index_add_(0, owners[start:start + 32], pooled.cpu())
        return F.normalize(vectors, dim=1).tolist()


# %% HTTP interface
class GenerateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=36000)
    max_length: int = Field(default=700, ge=1, le=3200, strict=True)


class EmbedInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    texts: list[Annotated[str, StringConstraints(min_length=1, max_length=2000)]] = Field(
        min_length=1, max_length=32
    )


def create_api(models, key):
    if not key.isascii() or not key.isprintable() or not 24 <= len(key) <= 128 or " " in key:
        raise ValueError("Use a separate TUTOR_API_KEY with 24-128 visible ASCII characters and no spaces.")
    expected = ("Bearer " + key).encode()
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    busy = threading.Lock()

    @api.middleware("http")
    async def guard(request: Request, call_next):
        actual = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(actual, expected):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 7 or int(length) > 512000:
                return JSONResponse({"detail": "Payload too large"}, status_code=413)
        result = await call_next(request)
        result.headers["Cache-Control"] = "no-store"
        return result

    @api.exception_handler(RequestValidationError)
    async def invalid(request, error):
        # Keep the original prompt and document text out of validation errors.
        return JSONResponse({"detail": "Invalid input"}, status_code=422)

    @contextmanager
    def gpu_slot():
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "GPU is busy. Wait for the current request.")
        try:
            yield
        except HTTPException:
            raise
        except Exception as exc:
            print("Inference failed:", type(exc).__name__)
            raise HTTPException(503, "Inference failed") from None
        finally:
            busy.release()

    @api.get("/health")
    def health():
        return {"service": "ai-tutor-v1", "gpu": models.gpu, "model": models.chat_id,
                "embedding": models.encoder_id, "dimension": models.dimension,
                "busy": busy.locked()}

    @api.post("/generate")
    def generate(data: GenerateInput):
        with gpu_slot():
            return {"response": models.generate_text(data.prompt, data.max_length)}

    @api.post("/embed")
    def embed(data: EmbedInput):
        with gpu_slot():
            return {"vectors": models.embed(data.texts)}

    return api


# %% Start the server on loopback
def start_server(api):
    # Bind the port before starting Uvicorn so another process cannot claim it.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(api, access_log=False, log_level="warning", loop="asyncio")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    for _ in range(150):
        if server.started:
            return server, thread, port
        if not thread.is_alive():
            break
        time.sleep(.1)
    server.should_exit = True
    sock.close()
    raise RuntimeError("The local API did not start. Restart the Kaggle session.")


def open_tunnel(port, token):
    import re
    from pyngrok import conf, ngrok
    logging.getLogger("pyngrok").setLevel(logging.CRITICAL)
    settings = conf.PyngrokConfig(auth_token=token, startup_timeout=30, config_version="2")
    try:
        tunnel = ngrok.connect(addr=f"127.0.0.1:{port}", proto="http", bind_tls=True,
                               inspect=False, pyngrok_config=settings)
    except Exception as exc:
        code = re.search(r"ERR_NGROK_\d+", str(exc))
        label = code.group() if code else type(exc).__name__
        raise RuntimeError(f"ngrok failed ({label}). Check the authtoken, internet and active endpoints.") from None
    if not tunnel.public_url.startswith("https://"):
        ngrok.disconnect(tunnel.public_url, pyngrok_config=settings)
        raise RuntimeError("HTTPS tunnel required.")
    return tunnel, settings
