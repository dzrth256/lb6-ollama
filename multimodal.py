import csv

import ollama

import config
import llm


def run_v1(m):
    with open(config.DATA / "v1" / "manifest.csv", encoding="utf-8") as f:
        items = list(csv.DictReader(f))

    rows = []
    for item in items:
        messages = [{
            "role": "user",
            "content": item["question"],
            "images": [str(config.DATA / "v1" / item["file"])]
        }]
        res = m.chat(("V1", item["variant"], item["id"]), messages, num_predict=200)
        text = llm.strip_thinking(res.text).strip()
        rows.append({**item, "response": text})
        print(f"V1 {item['id']}: {text[:70]}")

    report = "\n\n".join(
        f"{r['id']} ({r['category']}, {r['variant']})\n"
        f"Питання: {r['question']}\n"
        f"Очікувана відповідь: {r['expected']}\n"
        f"Відповідь моделі: {r['response']}"
        for r in rows
    )
    llm.save(m.model, "V1", report + "\n")


EXPERIMENTS = {"V1": run_v1}

if __name__ == "__main__":
    parser = llm.parser(EXPERIMENTS)
    parser.add_argument("--image")
    args = parser.parse_args()

    if args.exp:
        llm.run_all(EXPERIMENTS, args)
    else:
        image = args.image or input("Шлях до зображення: ").strip()
        message = {
            "role": "user",
            "content": "Що на цьому зображенні? Відповідай стисло.",
            "images": [image]
        }
        print(ollama.chat(model=args.model[0], messages=[message], think=False).message.content)