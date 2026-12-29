import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/marimo/moe/base")
tasks = json.load(open("/marimo/moe/tasks.json"))
def p(text, e):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, reasoning_effort=e)
lens = sorted(len(tok(p(t["text"].split("</code>")[0], "medium"), add_special_tokens=False).input_ids) for t in tasks)
print("prompt tokens: min", lens[0], "median", lens[12], "max", lens[-1], "total", sum(lens))
for e in ("low", "medium", "high"):
    print(e, repr(p("hi", e)[-300:]))
