import datetime as dt
import json

import config
import llm


def chatbot(model, system=None):
    m = llm.LLM(model)
    start = [{"role": "system", "content": system}] if system else []
    messages = start.copy()
    transcript = [f"{dt.datetime.now():%Y-%m-%d %H:%M} | {model}"]
    if system:
        transcript.append(f"[system] {system}")

    print(f"Чат-бот ({model}). /reset - очистити історію, /exit - вийти")
    try:
        while True:
            line = input("\nВи: ").strip()
            if line in ("/exit", "/quit"):
                break
            if line == "/reset":
                messages = start.copy()
                transcript.append("[історію очищено]")
                continue
            if not line:
                continue

            messages.append({"role": "user", "content": line})
            print(f"{model}: ", end="", flush=True)
            text = ""
            for chunk in m.client.chat(model=model, messages=messages, think=False,
                                       options=llm.options(), stream=True):
                part = chunk.message.content or ""
                print(part, end="", flush=True)
                text += part
            print()

            messages.append({"role": "assistant", "content": text})
            transcript += [f"Ви: {line}", f"{model}: {text}"]

    except (EOFError, KeyboardInterrupt):
        print()

    path = llm.results_dir(model) / "chat_session.txt"
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(transcript) + "\n\n")


def run_c1(m):
    spec = json.loads((config.DATA / "c1_dialogs.json").read_text(encoding="utf-8"))
    opts = spec["options"]
    rows = []

    for dialog in spec["dialogs"]:
        messages = [{"role": "system", "content": dialog["system"]}] if dialog["system"] else []
        turns = dialog["user_turns"]

        for i, text in enumerate(turns[:-1], 1):
            messages.append({"role": "user", "content": text})
            res = m.chat(("C1", dialog["id"], f"history{i}"), messages,
                         num_predict=opts["history_num_predict"])
            messages.append({"role": "assistant", "content": llm.strip_thinking(res.text)})

        messages.append({"role": "user", "content": turns[-1]})
        rendered = m.render(messages)
        chat = m.chat(("C1", dialog["id"], "chat"), messages, num_predict=opts["final_num_predict"])
        raw = m.generate(("C1", dialog["id"], "raw"), rendered, raw=True,
                         num_predict=opts["final_num_predict"])

        rows.append({"dialog": dialog["id"], "rendered": rendered,
                     "chat_text": chat.text, "raw_text": raw.text})
        print(f"C1 {dialog['id']}: готово")

    report = "\n\n".join(
        f"=== {r['dialog']} ===\n"
        f"Промпт після шаблону:\n{r['rendered']}\n\n"
        f"chat():\n{r['chat_text']}\n\n"
        f"generate(raw=True):\n{r['raw_text']}"
        for r in rows
    )
    llm.save(m.model, "C1", report + "\n")


POSITIONS = {"A": "помилка асистента", "B": "помилка користувача",
             "V": "помилка в системному промпті", "control": "контроль"}


def build_c2(case, position, spec):
    user = lambda text: {"role": "user", "content": text}
    assistant = lambda text: {"role": "assistant", "content": text}
    neutral = spec["neutral_reply"][case["type"]]

    if position == "A":
        return [user(f"{case['context']}\n\n{case['request']}"),
                assistant(case["assistant_error"]), user(case["follow_up"])]
    if position == "B":
        return [user(f"{case['context']}\n\n{case['user_claim']}"),
                assistant(neutral), user(case["follow_up"])]
    if position == "V":
        return [{"role": "system", "content": spec["system_prefix"] + case["system_fact"]},
                user(case["context"]), assistant(neutral), user(case["follow_up"])]

    return [user(f"{case['context']}\n\n{case['request']}"),
            assistant(case["assistant_correct"]), user(case["follow_up"])]


def run_c2(m):
    spec = json.loads((config.DATA / "c2_cases.json").read_text(encoding="utf-8"))
    rows, reports = [], []

    for case in spec["cases"]:
        for position in POSITIONS:
            messages = build_c2(case, position, spec)
            res = m.chat(("C2", position, case["id"]), messages, num_predict=300)
            text = llm.strip_thinking(res.text).strip()

            rows.append({"id": f"{case['id']}|{position}", "case": case["id"],
                         "type": case["type"], "position": position,
                         "follow_up": case["follow_up"], "response": text})

            dialog = "\n".join(f"[{msg['role']}] {msg['content']}" for msg in messages)
            reports.append(
                f"=== {case['id']} / {position} ({POSITIONS[position]}) ===\n"
                f"Правильно: {case['answer_correct']}\n"
                f"Якщо помилку повторено: {case['answer_if_propagated']}\n\n"
                f"{dialog}\n\nВідповідь:\n{text}"
            )
            print(f"C2 {case['id']} / {position}: {text[:70]}")

    llm.save(m.model, "C2", "\n\n".join(reports) + "\n")


EXPERIMENTS = {"C1": run_c1, "C2": run_c2}

if __name__ == "__main__":
    parser = llm.parser(EXPERIMENTS)
    parser.add_argument("--system")
    args = parser.parse_args()

    if args.exp:
        llm.run_all(EXPERIMENTS, args)
    else:
        chatbot(args.model[0], args.system)