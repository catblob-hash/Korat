"""DeepSeek-V4.1 prompts for the engine / reference: official encoding (encoding/encoding.py) + tokenizer.

  ds4_prompt.py encode <out_ids.json> [--user TEXT] [--system TEXT] [--thinking] [--effort N] [--text FILE]
                                       (--text: raw text without the chat template, prefixed with BOS)
  ds4_prompt.py decode <ids.json | ids as args...>
"""
import argparse, json, os, sys
HF = os.environ.get('DS4_HF', os.path.expanduser('~/ds41/hf'))
sys.path.insert(0, os.path.join(HF, 'encoding'))


def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd')
    e = sp.add_parser('encode'); e.add_argument('out')
    e.add_argument('--user', default=''); e.add_argument('--system', default='')
    e.add_argument('--thinking', action='store_true'); e.add_argument('--effort', default=None)
    e.add_argument('--text', default=None)
    d = sp.add_parser('decode'); d.add_argument('ids', nargs='+')
    a = ap.parse_args()
    t = tok()
    if a.cmd == 'encode':
        if a.text:
            prompt = '<｜begin▁of▁sentence｜>' + open(a.text).read()
        else:
            from encoding import encode_messages
            msgs = []
            if a.system:
                msgs.append({'role': 'system', 'content': a.system})
            msgs.append({'role': 'user', 'content': a.user})
            eff = int(a.effort) if a.effort and a.effort.isdigit() else a.effort
            prompt = encode_messages(msgs, thinking_mode='thinking' if a.thinking else 'chat',
                                     **({'reasoning_effort': eff} if a.thinking and eff else {}))
            if isinstance(prompt, tuple):
                prompt = prompt[0]
        ids = t.encode(prompt, add_special_tokens=False)
        json.dump(ids, open(a.out, 'w'))
        print(len(ids), 'tokens:', repr(prompt[:200]))
    else:
        if len(a.ids) == 1 and a.ids[0].endswith('.json'):
            ids = json.load(open(a.ids[0]))
        else:
            ids = [int(v) for v in a.ids]
        print(t.decode(ids, skip_special_tokens=False))


if __name__ == '__main__':
    main()
