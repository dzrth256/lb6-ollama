"""Вбудовує локальні картинки з markdown-клітинок у сам ноутбук (attachments).
Запуск: python embed_images.py [ноутбук.ipynb]  (за замовчуванням report.ipynb)"""
import base64, json, re, sys
from pathlib import Path

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif"}
# картинка-вкладення, обгорнута в будь-який HTML-тег (<div>, <p>, <figure>, ...):
# всередині HTML-блоку markdown не розбирається, і картинка показується як текст
WRAPPED = re.compile(r"<(\w+)\b[^>]*>\s*(!\[[^\]]*\]\(attachment:[^)\s]+\))\s*</\1\s*>", re.S)

nb_path = Path(sys.argv[1] if len(sys.argv) > 1 else "report.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))
changed = False

def is_local(src):
    return not re.match(r"^(https?:|data:|attachment:)", src)

for n, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "markdown":
        continue
    text = "".join(cell["source"])
    attachments = cell.get("attachments", {})

    def embed(src, alt):
        path = (nb_path.parent / src).resolve()
        mime = MIME.get(path.suffix.lower())
        if not is_local(src) or mime is None or not path.exists():
            return None
        attachments[path.name] = {mime: base64.b64encode(path.read_bytes()).decode()}
        return f"![{alt}](attachment:{path.name})"

    def html_img(m):
        tag = m.group(0)
        src = re.search(r'src\s*=\s*"([^"]*)"', tag)
        alt = re.search(r'alt\s*=\s*"([^"]*)"', tag)
        new = embed(src.group(1), alt.group(1) if alt else "") if src else None
        return new or tag

    def md_img(m):
        return embed(m.group(2), m.group(1)) or m.group(0)

    new_text = re.sub(r"<img\b[^>]*>", html_img, text, flags=re.S)
    new_text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", md_img, new_text)
    prev = None
    while prev != new_text:  # знімаємо обгортки, навіть вкладені
        prev = new_text
        new_text = WRAPPED.sub(r"\2", new_text)

    if new_text != text:
        lines = new_text.split("\n")
        cell["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
        if attachments:
            cell["attachments"] = attachments
        changed = True
        print(f"клітинка {n}: {new_text!r}, вкладення: {list(attachments)}")

if changed:
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
else:
    print("змін немає")
