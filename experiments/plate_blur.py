import random

import config
import llm

DATA = config.DATA / "v2"
QUESTION = "Який номер на знаку?"
LEVELS = [0, 4, 8, 12, 16, 20, 24, 28, 34, 40]

PLATES = {
    "P01": "КІ 5234 РР",
    "P02": "ВК 1681 ІС",
    "P03": "ВІ 9118 НС",
    "P04": "ВЕ 8042 СО",
    "P05": "АН 0041 СВ",
    "P06": "КІ 4706 ВО",
    "P07": "АА 8032 ТМ",
    "P08": "АЕ 6508 КМ",
    "P09": "АТ 6166 ХР",
    "P10": "ВК 1250 ХМ",
    "P11": "АІ 9133 РК",
    "P12": "АО 7494 ЕТ",
    "P13": "ВО 9460 КА",
    "P14": "СЕ 6043 МО",
    "P15": "АК 1485 НС",
    "P16": "ВЕ 8166 ВН",
    "P17": "ВС 9833 ОН",
    "P18": "ВС 4237 НС",
    "P19": "ВВ 8404 РА",
    "P20": "ВН 3678 ЕА",
    "BLANK": ""
}


def main():
    images = [(pid, r) for pid in PLATES for r in LEVELS]

    for model in config.MODELS:
        m = llm.LLM(model)
        order = images.copy()
        random.Random(f"{model}-v2").shuffle(order)

        for pid, r in order:
            file = DATA / f"{pid.lower()}_r{r:02d}.png"
            messages = [{
                "role": "user",
                "content": QUESTION,
                "images": [str(file)]
            }]

            m.chat(
                ("V2", f"r{r:02d}", pid),
                messages,
                num_predict=200,
                top_logprobs=5,
                meta={"plate_id": pid, "plate": PLATES[pid], "radius": r}
            )

        print(f"{model}: {len(order)} зображень")


if __name__ == "__main__":
    main()