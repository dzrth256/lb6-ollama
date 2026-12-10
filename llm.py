import argparse
import datetime as dt
import importlib.metadata
import json
import re
import time
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import httpx
from ollama import Client

import config

THINK_RE = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)

RESPONSE_FIELDS = (
    "done_reason", "prompt_eval_count", "eval_count",
    "prompt_eval_duration", "eval_duration", "load_duration", "total_duration"
)


def strip_thinking(text):
    return THINK_RE.sub("", text or "")


def options(**overrides):
    return {**config.BASE_OPTIONS, **overrides}


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def results_dir(model):
    path = config.RESULTS / model.replace(":", "-").replace("/", "_")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(model, exp, text):
    (results_dir(model) / f"{exp}.txt").write_text(text, encoding="utf-8")


class LLM:
    def __init__(self, model, fresh=False):
        self.model = model
        self.client = Client(host=config.HOST, timeout=900)
        self.http = httpx.Client(base_url=config.HOST, timeout=900)
        self.cache = {}

        if not fresh and config.RAW_LOG.exists():
            with config.RAW_LOG.open(encoding="utf-8") as f:
                self.cache = {
                    r["key"]: r for r in map(json.loads, f)
                    if r.get("type") == "call"
                }

    @cached_property
    def model_id(self):
        return next((m.digest[:12] for m in self.client.list().models
                     if m.model == self.model and m.digest), "?")

    def log(self, record):
        config.RAW_LOG.parent.mkdir(parents=True, exist_ok=True)
        with config.RAW_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def describe(self):
        show = self.client.show(self.model)
        self.log({
            "type": "run",
            "ts": now(),
            "model": self.model,
            "model_id": self.model_id,
            "ollama_version": self.http.get("/api/version").json().get("version"),
            "ollama_python": importlib.metadata.version("ollama"),
            "format": show.details.format,
            "family": show.details.family,
            "parameter_size": show.details.parameter_size,
            "quantization": show.details.quantization_level,
            "capabilities": list(show.capabilities or [])
        })

    def warmup(self):
        self.client.generate(model=self.model, prompt="Привіт",
                             think=False, options=options(num_predict=1))

    def unload(self):
        self.client.generate(model=self.model, prompt="", keep_alive=0)

    def render(self, messages):
        payload = {
            "model": self.model, "messages": messages,
            "think": False, "stream": False,
            "options": options(), "_debug_render_only": True
        }
        return self.http.post("/api/chat", json=payload).json()["_debug_info"]["rendered_template"]

    def generate(self, key, prompt, *, raw=False, top_logprobs=0, meta=None, **opts):
        return self.run("generate", key, prompt, opts, raw, top_logprobs, meta)

    def chat(self, key, messages, *, top_logprobs=0, meta=None, **opts):
        return self.run("chat", key, messages, opts, top_logprobs=top_logprobs, meta=meta)

    def run(self, kind, key, request, opts, raw=False, top_logprobs=0, meta=None):
        full_key = "|".join(map(str, (*key[:3], self.model, *key[3:])))
        call_options = options(**opts)
        shown = request

        if kind == "chat":
            shown = [
                {**m, "images": [str(Path(p).resolve().relative_to(config.ROOT))
                                 for p in m["images"]]}
                if m.get("images") else m for m in request
            ]

        if full_key in self.cache:
            old = self.cache[full_key]
            expected = {
                "input": shown, "options": call_options,
                "kind": kind, "raw": raw
            }
            old_top = old.get("top_logprobs", max(
                (len(t["top"]) for t in old.get("logprobs") or []), default=0
            ))
            if any(old.get(k) != v for k, v in expected.items()) or old_top != top_logprobs:
                raise ValueError(f"Параметри кешованого виклику змінилися: {full_key}")

            return SimpleNamespace(**old, cached=True)

        started = time.perf_counter()

        if kind == "generate":
            extra = {} if raw else {"think": False}
            if top_logprobs:
                extra.update(logprobs=True, top_logprobs=top_logprobs)

            resp = self.client.generate(
                model=self.model, prompt=request, raw=raw,
                options=call_options, **extra
            )
            text = resp.response or ""

        else:
            messages = [
                {**m, "images": [Path(p).read_bytes() for p in m["images"]]}
                if m.get("images") else m for m in request
            ]
            extra = {"think": False}
            if top_logprobs:
                extra.update(logprobs=True, top_logprobs=top_logprobs)

            resp = self.client.chat(
                model=self.model, messages=messages,
                options=call_options, **extra
            )
            
            text = resp.message.content or ""

        logprobs = [
            {
                "t": lp.token,
                "lp": lp.logprob,
                "top": [[a.token, a.logprob] for a in lp.top_logprobs or []]
            }
            for lp in (getattr(resp, "logprobs", None) or [])
        ] or None

        record = {
            "type": "call", "ts": now(), "key": full_key,
            "exp": key[0], "cond": key[1], "item": key[2],
            "model": self.model, "model_id": self.model_id,
            "kind": kind, "raw": raw, "input": shown,
            "options": call_options, "think": None if raw else False,
            "seconds": round(time.perf_counter() - started, 2),
            "text": text,
            **{f: getattr(resp, f, None) for f in RESPONSE_FIELDS},
            "logprobs": logprobs,
            "top_logprobs": top_logprobs
        }

        record.update(meta or {})
        self.log(record)
        self.cache[full_key] = record
        return SimpleNamespace(**record, cached=False)


def parser(experiments):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", choices=list(experiments))
    p.add_argument("--model", nargs="+", default=config.MODELS)
    p.add_argument("--fresh", action="store_true")
    return p


def run_all(experiments, args):
    for model in args.model:
        m = LLM(model, fresh=args.fresh)
        m.describe()
        m.warmup()
        try:
            for name in args.exp:
                experiments[name](m)
        finally:
            m.unload()