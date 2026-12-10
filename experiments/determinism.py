import json
import sys

import config
import llm

PROMPTS = {
    "C1-1": ("C1", "C1-1", "chat", 60),
    "R2-B": ("C2", "B", "R2", 20),
    "R3-control": ("C2", "control", "R3", 20)
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 90

    with config.RAW_LOG.open(encoding="utf-8") as f:
        source = {
            (r["exp"], r["cond"], r["item"], r["model"]): r["input"]
            for r in map(json.loads, f)
            if r["type"] == "call" and r["exp"] in ("C1", "C2")
        }

    for model in config.MODELS:
        m = llm.LLM(model)
        inputs = {}

        for pid, (exp, cond, item, _) in PROMPTS.items():
            messages = source[(exp, cond, item, config.MODELS[0])]
            inputs[(pid, "chat")] = messages
            inputs[(pid, "raw")] = m.render(messages)

        for i in range(n):
            for method in ("chat", "raw"):
                for pid, (exp, cond, item, limit) in PROMPTS.items():
                    key = ("DET", method, pid, i)
                    request = inputs[(pid, method)]
                    meta = {
                        "repeat": i,
                        "source": {
                            "exp": exp,
                            "cond": cond,
                            "item": method if exp == "C1" else item
                        }
                    }

                    if method == "chat":
                        m.chat(key, request, num_predict=limit, meta=meta)
                    else:
                        m.generate(key, request, raw=True, num_predict=limit, meta=meta)

        print(f"{model}: {n} повторів готово")


if __name__ == "__main__":
    main()