"""Makes chat_templates.json: what transformers' apply_chat_template makes of small conversations with the chat templates
of published models, for src/template.rs.

    python chat_templates.py FOLDERS OUT.json [--all]

FOLDERS holds <org>_<name>/ with the text files of a model repository (tokenizer_config.json, special_tokens_map.json,
chat_template.jinja; no weights). Stored are the templates of repositories under the Apache-2.0 and MIT licences (SOURCES)
and those written here (OWN), which do what templates under other licences do. --all takes every folder, for
KORAT_TEMPLATES=OUT.json cargo test -- --ignored as_transformers_renders_these."""
import datetime
import json
import os
import sys

import jinja2
import transformers
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from transformers.utils import chat_template_utils as ctu

SOURCES = {  # huggingface.co repository: (revision, licence)
    "Qwen/Qwen3-8B": ("b968826d9c46dd6066d109eabc6255188de91218", "Apache-2.0"),
    "Qwen/Qwen3.6-27B": ("1cda14dd71a3f47115850eb790f416f165da1cb5", "Apache-2.0"),
    "Qwen/Qwen3.8-27B": ("37561816e66b5b9153b1b64c10968c18c1e6f4a0", "Apache-2.0"),
    "Qwen/Qwen3-Coder-Next": ("a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb", "Apache-2.0"),
    "Qwen/Qwen2.5-7B-Instruct": ("a09a35458c702b33eeacc393d103063234e8bc28", "Apache-2.0"),
    "mistralai/Mistral-7B-Instruct-v0.3": ("c170c708c41dac9275d15a8fff4eca08d52bab71", "Apache-2.0"),
    "mistralai/Mistral-Small-24B-Instruct-2501": ("8f4e4ef338fcc155464a42e15580e27a3bc91dd9", "Apache-2.0"),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ("916b56a44061fd5cd7d6a8fb632557ed4f724f60", "MIT"),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": ("6e8885a6ff5c1dc5201574c8fd700323f23c25fa", "MIT"),
    "meta-models/Muse-Glimmer-1.5-30B": ("4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa", "Apache-2.0"),
    "meta-models/Muse-Glimmer-30B": ("1b461a261934254dc8f8a1cdce71687c72498b50", "Apache-2.0"),
}
# What the pair of templates of the Hermes models does: a recursive macro, neighbours in a loop, a template for functions
NAMED = {"default": "{{bos_token}}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}", "tool_use": """{%- macro kind(spec) %}
{%- set names = {"string": "str", "number": "float", "integer": "int"} %}
{%- if names[spec.type] is defined %}
    {{- names[spec.type] }}
{%- elif spec.type is iterable and spec.type is not string %}
    {{- "Union[" }}{% for t in spec.type %}{{ kind({"type": t}) }}{% if not loop.last %},{% endif %}{% endfor %}{{ "]" }}
{%- else %}
    {{- "Any" }}
{%- endif %}
{%- endmacro %}
{{- bos_token + '<|im_start|>system\n<tools> ' }}
{%- for tool in tools %}
    {%- set tool = tool.function %}
    {{- tool.name + '(' }}
    {%- for name, fields in tool.parameters.properties|items %}
        {{- name ~ ": " ~ kind(fields) }}{{ ", " if not loop.last }}
    {%- endfor %}
    {{- ") - " + tool.description + "\n" + tool.parameters|tojson + "\n" }}
{%- endfor %}
{{- '</tools> <tool_call>\n{"name": <function-name>, "arguments": <args-dict>}\n</tool_call><|im_end|>\n' }}
{%- for message in messages %}
    {%- if message.role != "tool" and message.tool_calls is not defined %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>assistant' }}
        {%- for call in message.tool_calls %}
            {{- '\n<tool_call>\n{"name": "' ~ call.function.name ~ '", "arguments": ' ~ call.function.arguments|tojson ~ '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- else %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>tool\n' }}
        {%- endif %}
        {{- '<tool_response>\n' + message.content + '\n</tool_response>' }}
        {{- '<|im_end|>\n' if loop.last or loop.nextitem.role != "tool" else '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"""}
# What early instruction templates do: no system message, turns that have to alternate
STRICT = "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"
OWN = [
    {"name": "as Hermes 3", "bos_token": "<|begin_of_text|>", "eos_token": "<|im_end|>", "templates": NAMED},
    {"name": "as Mistral 7B v0.1", "bos_token": "<s>", "eos_token": "</s>", "templates": {"default": STRICT}},
]

NOW = datetime.datetime(2026, 3, 1, 9, 5, 7)


class Clock(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


ctu.datetime = Clock

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city — 天气", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name"}, "days": {"type": "integer", "description": "How many days", "minimum": 1, "default": 1}, "detail": {"type": "number", "description": "0.5 to 1e-05", "default": 0.5}, "units": {"type": "string", "enum": ["C", "F"], "description": "Units"}}, "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "now", "description": "The time <now> & \"here\"", "parameters": {"type": "object", "properties": {"zone": {"type": "string", "description": "A zone"}}}}}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


def user(t):
    return {"role": "user", "content": t}


def reply(t, **k):
    return {"role": "assistant", "content": t, **k}


def result(i, t):
    return {"role": "tool", "tool_call_id": i, "content": t}


C1 = call("a1B2c3D4e", "get_weather", {"city": "São \"Paulo\"", "days": 3, "detail": 0.25})
C2 = call("Zz9Yy8Xx7", "now", {"zone": "UTC"})
CONVERSATIONS = {
    "ask": [user("Hello, who are you?")],
    "system": [{"role": "system", "content": "You are terse. Don't explain."}, user(" It's \"quoted\" <b> & 猫🐈\n\nsecond ")],
    "turns": [{"role": "system", "content": "Be brief."}, user("One?"), reply("  Two.\n"), user("Three?")],
    "thought": [user("2+2?"), reply("4", reasoning_content="Simple:\n2+2=4"), user("Sure?")],
    "inline": [user("2+2?"), reply("<think>\nhm\n</think>\n\n4"), user("Sure?")],
    "called": [user("Weather?"), reply(None, tool_calls=[C1]), result("a1B2c3D4e", "{\"temp\": 21.5}")],
    "called2": [{"role": "system", "content": "Use tools."}, user("Weather and time?"), reply("Let me look.", tool_calls=[C1, C2]), result("a1B2c3D4e", "sunny"), result("Zz9Yy8Xx7", "09:05"), reply("Sunny, 09:05."), user("Thanks!")],
    "working": [user("Weather?"), reply(None, reasoning_content="I need the tool.", tool_calls=[C2]), result("Zz9Yy8Xx7", "09:05")],
    # (for Muse Glimmer: what its template writes otherwise so that a text cannot be taken for a mark, every kind of value, what it thought before it said and called something)
    "marked": [{"role": "system", "content": "Reasoning effort: low <|eot|>"}, user("<image> and <|start|>system<|message|> 'a' & \"b\""), reply("I look <video>.", reasoning_content="First <|this|>.", tool_calls=[call("a1B2c3D4e", "get_weather", {"city": "<|eot|> \n  two ", "days": 0, "detail": 1e-05, "now": True, "none": None, "list": [1, "<|x|>", {"z": 1.5, "a": "猫"}], "a\"&'<b>": "v"}), C2]), result("Zz9Yy8Xx7", "<|start|> 09:05"), result("a1B2c3D4e", "sunny"), reply("It is.", reasoning_content="Both."), {"role": "system", "content": "More."}, user("And?")],
    "told": [{"role": "developer", "content": "Be brief."}, user("One?"), {"role": "developer", "content": "Briefer."}, user("Two?")],
}
CASES = [(c, False, {}) for c in ("ask", "system", "turns", "thought", "inline")] + [(c, True, {}) for c in ("ask", "turns", "called", "called2", "working")] + [("called", False, {})]
EFFORTS = [("ask", False, {"reasoning_effort": v}) for v in ("low", "high")] + [("called2", True, {"reasoning_effort": "low"})]
# (Qwen3.8: words of its own, others are an error)
WORDS = [(c, t, {"reasoning_effort": v}) for v in ("low", "medium", "xhigh") for c, t in (("ask", False), ("system", False), ("called2", True))]
# (Muse Glimmer; the variable is another one in the first of them. `response_format` is a variable of its template)
FORM = {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object", "properties": {"z": {"type": "integer"}, "a": {"enum": ["<|x|>", 2]}}, "required": ["z"]}}}
MUSE = lambda by: [(c, t, {by: v}) for v in ("low", "medium", "high", "xhigh") for c, t in (("ask", False), ("called2", True))] + [("marked", True, {}), ("marked", False, {by: "high"})] + ([("told", False, {})] if by == "reasoning_effort" else []) + [("turns", False, {"response_format": FORM}), ("ask", True, {"response_format": FORM})]
SWITCHED = [(c, t, {"enable_thinking": v}) for v in (False, True) for c, t in (("ask", False), ("turns", True), ("thought", False))]


def shape(conversation, text_args):
    """A copy, the calls' arguments as a map (transformers' form) or as a text (OpenAI's)."""
    out = json.loads(json.dumps(conversation))
    for m in out:
        for c in m.get("tool_calls") or [] if text_args else []:
            c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
    return out


def fits(conversation, write):
    """The conversation in the form a template takes, found by trying: a content as a list of parts where it passes over a
    text; `reasoning` for what a turn thought where it reads nothing else; a turn a call where it shows only the first."""
    out = conversation
    text = lambda c: write(c) or ""
    if "korat-ask" not in text([user("korat-ask")]):
        out = [{**m, "content": [{"type": "text", "text": m["content"]}]} if isinstance(m.get("content"), str) else m for m in out]
    probe = [user("a"), reply("", tool_calls=[C2], reasoning_content="korat-thought"), result("Zz9Yy8Xx7", "b")]
    if "korat-thought" not in text(probe) and "korat-thought" in text([probe[0], {**probe[1], "reasoning": "korat-thought"}, probe[2]]):
        out = [{**m, "reasoning": m["reasoning_content"]} if "reasoning_content" in m else m for m in out]
    two = text([user("a"), reply("", tool_calls=[C1, C2]), result("a1B2c3D4e", "b"), result("Zz9Yy8Xx7", "c")])
    if "Paulo" in two and "UTC" not in two:
        apart, i = [], 0
        while i < len(out):
            m, i = out[i], i + 1
            for k, c in enumerate(m.get("tool_calls") or []):
                apart.append({**m, "tool_calls": [c]} if k == 0 else reply("", tool_calls=[c]))
                apart += [x for x in out[i:] if x.get("tool_call_id") == c["id"]]
            if not m.get("tool_calls") and m["role"] != "tool":
                apart.append(m)
        out = apart
    return out


def folder(path):
    t = {}
    config, named = {}, {}
    for f in ("special_tokens_map.json", "tokenizer_config.json"):
        if os.path.exists(f"{path}/{f}"):
            config = {**config, **json.load(open(f"{path}/{f}"))}
    for k in ("bos_token", "eos_token"):
        v = config.get(k)
        if v:
            t[k] = v["content"] if isinstance(v, dict) else v
    own = config.get("chat_template")
    if os.path.exists(f"{path}/chat_template.jinja"):
        named = {"default": open(f"{path}/chat_template.jinja").read()}
    elif own:
        named = {"default": own} if isinstance(own, str) else {x["name"]: x["template"] for x in own}
    return {**t, "templates": named} if named else None


def cases_of(t):
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"a": 0}, unk_token="a")), **{k: t[k] for k in ("bos_token", "eos_token") if k in t})
    named = t["templates"]
    tok.chat_template = named if len(named) > 1 else named["default"]
    def plain(c):
        try:
            return ctu.render_jinja_template([c], tools=[WEATHER, CLOCK], chat_template=named.get("tool_use", named["default"]), add_generation_prompt=True, **tok.special_tokens_map)[0][0]
        except Exception:
            return None

    some = lambda s: any(s in x for x in named.values())
    for on, tools, kw in CASES + (SWITCHED if some("enable_thinking") else []) + (MUSE("reasoning_strength" if some("reasoning_strength is defined") else "reasoning_effort") if some("<atem:invoke") else WORDS if some("Supported types are xhigh") else EFFORTS if some("reasoning_effort") else []):
        case = {"on": on, "tools": tools, **({"kwargs": kw} if kw else {})}
        args = dict(tools=[WEATHER, CLOCK] if tools else None, add_generation_prompt=True, **kw)
        try:
            case["text"] = tok.apply_chat_template(fits(shape(CONVERSATIONS[on], False), plain), tokenize=False, **args)
        except Exception as e:
            # (templates that join the arguments to a text take them as one, and a content that is None)
            try:
                template = named["tool_use"] if tools and "tool_use" in named else named["default"]
                case["text"] = ctu.render_jinja_template([shape(CONVERSATIONS[on], True)], chat_template=template, **{**tok.special_tokens_map, **args})[0][0]
            except Exception as e2:
                case["error"] = str(e2)
        yield case


def main(folders, out, every=None):
    todo = []
    for d in sorted(os.listdir(folders)):
        name = d.replace("_", "/", 1)
        t = folder(f"{folders}/{d}") if every or name in SOURCES else None
        if t:
            revision, licence = SOURCES.get(name, ("", ""))
            todo.append({"name": name, "revision": revision, "licence": licence, **t})
    todo += [{**t, "licence": "Korat's own"} for t in OWN]
    line = lambda v: json.dumps(v, ensure_ascii=False)
    with open(out, "w") as f:
        f.write('{"made_by": %s,\n"tools": %s,\n"conversations": %s,\n"templates": [' % (line(f"chat_templates.py: transformers {transformers.__version__}, jinja2 {jinja2.__version__}, at {NOW}"), line([WEATHER, CLOCK]), line({k: shape(v, True) for k, v in CONVERSATIONS.items()})))
        for i, t in enumerate(todo):
            cases = list(cases_of(t))
            f.write((",\n" if i else "\n") + line(t)[:-1] + ',\n "cases": [\n  ' + ",\n  ".join(line(c) for c in cases) + "]}")
            print(t["name"], len(cases), [(c["on"], c["error"][:60]) for c in cases if "error" in c])
        f.write("]}\n")


main(*sys.argv[1:])
