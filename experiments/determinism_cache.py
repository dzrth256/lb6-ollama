import time

import config
import llm

N = {"fresh": 30, "cached": 90}


def unload(m):
    m.unload()
    while any(m.model in (r.get("name"), r.get("model"))
              for r in m.http.get("/api/ps").json()["models"]):
        time.sleep(0.5)


def main():
    m = llm.LLM(config.MODELS[0])
    prompt = m.cache[f"C1|C1-1|raw|{m.model}"]["input"]

    for cond, n in N.items():
        todo = [i for i in range(n)
                if f"DETC|{cond}|C1-1|{m.model}|{i}" not in m.cache]

        if todo and cond == "cached":
            m.client.generate(
                model=m.model, prompt=prompt, raw=True,
                options=llm.options(num_predict=60),
                logprobs=True, top_logprobs=5
            )

        for i in todo:
            if cond == "fresh":
                unload(m)

            m.generate(
                ("DETC", cond, "C1-1", i), prompt,
                raw=True, num_predict=60, top_logprobs=5,
                meta={"repeat": i}
            )

        print(f"{cond}: {n} викликів")


if __name__ == "__main__":
    main()