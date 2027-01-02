"""Makes what llm.rs's test `ids_as_transformers` compares with: the token ids of the conversations of chat_templates.py.

    python chat_ids.py FOLDERS TEMPLATES.json OUT.json

FOLDERS as chat_templates.py has them (with the tokenizers' files), TEMPLATES.json from it with --all. Ids are
transformers' AutoTokenizer's; of a folder with a class of its own, whose code is not run here, and of the classes that
transformers 5 makes anew from the vocabulary, tokenizer.json's as it stands."""
import json
import os
import sys

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
from transformers import AutoTokenizer, PreTrainedTokenizerFast

PLAIN = ["Once upon a time", "  two spaces, a tab\tand\n\n\nlines ", "猫が好き。🐈‍⬛ Ünïcödé", "def f(x):\n    return x**2  # 3.14159", "<b>it's</b> 1234567890"]


def main(folders, templates, out):
    t = json.load(open(templates))
    done = []
    for e in t["templates"]:
        folder = e["name"].replace("/", "_")
        path = f"{folders}/{folder}"
        if not os.path.isdir(path):
            continue
        try:
            tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
            # (transformers 5 makes these two anew from the vocabulary, not as the makers' tokenizer.json has them)
            if type(tok).__name__ in ("LlamaTokenizer", "GPT2Tokenizer"):
                raise ValueError
        except Exception as x:
            tok = PreTrainedTokenizerFast(tokenizer_file=path + "/tokenizer.json", bos_token=e.get("bos_token"))
        ids = lambda s, special: tok(s, add_special_tokens=special).input_ids
        done.append({"folder": folder, "class": type(tok).__name__, "bos": tok.bos_token_id, "cases": [{**c, "ids": ids(c["text"], False)} for c in e["cases"] if "text" in c], "plain": [[p, ids(p, True)] for p in PLAIN]})
        print(folder, type(tok).__name__, len(done[-1]["cases"]))
    json.dump({"tools": t["tools"], "conversations": t["conversations"], "folders": done}, open(out, "w"), ensure_ascii=False)


main(*sys.argv[1:])
