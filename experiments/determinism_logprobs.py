import config
import llm


def main():
    m = llm.LLM(config.MODELS[0])

    prompts = {
        "C1-1": m.cache[f"C1|C1-1|raw|{m.model}"]["input"]
    }
    for item in ["R2-B", "R3-control"]:
        prompts[item] = m.cache[f"DET|raw|{item}|{m.model}|0"]["input"]

    plan = [
        (cond, i, "C1-1", top)
        for i in range(40)
        for cond, top in [("pairs-lp", 5), ("pairs-nolp", 0)]
    ]
    plan += [
        ("rotation", i, item, 0)
        for i in range(30)
        for item in prompts
    ]

    for cond, i, item, top in plan:
        m.generate(
            ("DETL", cond, item, i), prompts[item],
            raw=True,
            num_predict=60 if item == "C1-1" else 20,
            top_logprobs=top,
            meta={"repeat": i, "logprobs_requested": bool(top)}
        )

    print(f"{len(plan)} викликів")


if __name__ == "__main__":
    main()