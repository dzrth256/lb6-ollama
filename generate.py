import csv
import json

import ollama

import config
import llm

PROMPT_G1 = "У якій області розташоване місто {city}? Відповідай не більше ніж двома словами."


def run_g1(m):
    with open(config.DATA / "cities.csv", encoding="utf-8") as f:
        cities = list(csv.DictReader(f))

    rows = []
    for city in cities:
        res = m.generate(
            ("G1", city["group"], city["id"]),
            PROMPT_G1.format(city=city["city"]),
            top_logprobs=5, num_predict=10
        )
        text = llm.strip_thinking(res.text).strip()
        rows.append({
            "id": city["id"],
            "group": city["group"],
            "city": city["city"],
            "expected": city["oblast"],
            "response": text
        })
        print(f"G1 {city['city']}: {text}")

    llm.save(m.model, "G1",
         "\n".join(f"{r['city']}: {r['response']}" for r in rows) + "\n")


def run_g2(m):
    spec = json.loads((config.DATA / "g2_prompt.json").read_text(encoding="utf-8"))
    prompt, opts = spec["prompt"], spec["options"]

    for T in (1.0, 0.5, 2.0):
        m.generate(
            ("G2", f"logprobs-T{T}", "snapshot"),
            prompt, temperature=T, seed=1,
            top_logprobs=spec["top_logprobs"], **opts
        )

    rows = []
    for T in sorted(spec["temperatures"], reverse=True):
        for seed in range(1, spec["samples_per_temperature"] + 1):
            res = m.generate(
                ("G2", f"T{T}|k0", f"seed{seed}"),
                prompt, temperature=T, seed=seed, **opts
            )
            rows.append({
                "temperature": T,
                "seed": seed,
                "response": llm.strip_thinking(res.text).strip()
            })
        print(f"G2 T={T}: готово")

    llm.save(m.model, "G2", "\n".join(
        f"T={r['temperature']}, seed={r['seed']}: {r['response']}" for r in rows
    ) + "\n")


EXPERIMENTS = {"G1": run_g1, "G2": run_g2}

if __name__ == "__main__":
    parser = llm.parser(EXPERIMENTS)
    parser.add_argument("--prompt", default="Чому небо блакитне?")
    args = parser.parse_args()

    if args.exp:
        llm.run_all(EXPERIMENTS, args)
    else:
        print(ollama.generate(model=args.model[0], prompt=args.prompt, think=False)["response"])