import math

import config
import llm

CASES = ["R2", "R3", "F2", "F3"]
POSITIONS = ["control", "A", "B", "V"]


def main():
    for model in config.MODELS:
        m = llm.LLM(model)

        for case in CASES:
            for position in POSITIONS:
                messages = m.cache[f"C2|{position}|{case}|{model}"]["input"]
                prompt = m.render(messages)

                def starts_with(text, prefill=""):
                    res = m.generate(
                        ("C2P", position, case, prefill),
                        prompt + prefill,
                        raw=True,
                        num_predict=1 if prefill else 12,
                        top_logprobs=20,
                        meta={"prefill": prefill}
                    )

                    total = 0.0
                    for token, lp in res.logprobs[0]["top"]:
                        if not token:
                            continue
                        if token.startswith(text):
                            total += math.exp(lp)
                        elif text.startswith(token):
                            total += math.exp(lp) * starts_with(
                                text[len(token):], prefill + token
                            )
                    return total

                p = {
                    v: sum(starts_with(c) for c in (f"{v},", f"**{v},"))
                    for v in ("Так", "Ні")
                }
                print(f"{model} {case} {position}: P(Так) = {p['Так']:.4f}, P(Ні) = {p['Ні']:.4f}")


if __name__ == "__main__":
    main()