#!/usr/bin/env python3
"""NemoChonk's prompts as mistral-common writes them (its v15 tokenizer), for backend/src/template.rs: nemochonk.py OUT_DIR
Makes tekken.json (a constructed vocabulary: the bytes and some hundred words, the published file's pattern, special tokens and settings) and nemochonk_prompts.json: conversations with their tokens."""
import base64, json, sys
import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
NAMED = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]",
         13: "[IMG_END]", 14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 19: "[TOOL_CONTENT]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]",
         35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
TEXT = ("the weather in Paris is sunny and warm today. What is the weather? You are a helpful assistant {\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {}}} "
        "reasoning_effort high low max 12 345 6789 thinking about it first Grüße 你好，世界 \n\n    def f(x):\n        return x + 1\n")


def words():
    """bytes, then the pairs of TEXT by how often they stand there: a small tokenizer that merges"""
    have = [bytes([b]) for b in range(256)]; seq = [[bytes([b]) for b in w.encode()] for w in TEXT.replace(" ", "\x00 ").split("\x00")]
    while len(have) < 460:
        n = {}
        for w in seq:
            for p in zip(w, w[1:]): n[p] = n.get(p, 0) + 1
        if not n: break
        a, b = max(n, key=lambda p: (n[p], p)); have.append(a + b)
        for w in seq:
            i = 0
            while i + 1 < len(w):
                if (w[i], w[i + 1]) == (a, b): w[i:i + 2] = [a + b]
                i += 1
    return have


def tekken(out):
    v = words(); n = 1000 + len(v)
    d = {"config": {"pattern": PATTERN, "num_vocab_tokens": len(v), "default_vocab_size": n, "default_num_special_tokens": 1000, "version": "v15"},
         "vocab": [{"rank": i, "token_bytes": base64.b64encode(w).decode(), "token_str": w.decode(errors="replace")} for i, w in enumerate(v)],
         "special_tokens": [{"rank": i, "token_str": NAMED.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)],
         "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
         "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]}, "json_schema": {"type": "json_schema", "accepts_none": False, "default": None}}}
    json.dump(d, open(out + "/tekken.json", "w"), ensure_ascii=True)


def main(out):
    tekken(out); t = MistralTokenizer.from_file(out + "/tekken.json"); cases = []
    P = {"type": "object", "properties": {"city": {"type": "string", "description": "a city"}, "days": {"type": "integer"}}, "required": ["city"]}
    tool = Tool(function=Function(name="get_weather", description="the weather in a city", parameters=P)); bare = Tool(function=Function(name="now", parameters={}))
    call = lambda i, n, a: ToolCall(id=i, function=FunctionCall(name=n, arguments=a)); pic = lambda w, h: Image.fromarray(np.full((h, w, 3), 128, np.uint8))
    U, A, S, T = UserMessage, AssistantMessage, SystemMessage, ToolMessage
    talks = {
        "one question": ([U(content="What is the weather?")], None, None),
        "system, turns": ([S(content="You are a helpful assistant."), U(content="What is the weather in Paris?"), A(content="sunny"), U(content="Grüße, 你好，世界 12345 6789")], "low", None),
        "thought": ([U(content="What?"), A(content=[ThinkChunk(thinking="thinking about it first"), TextChunk(text="the weather")]), U(content="today?")], "max", None),
        "tools": ([S(content="You are a helpful assistant."), U(content="weather in Paris?")], "high", [tool, bare]),
        "calls": ([U(content="weather in Paris?"), A(content="first", tool_calls=[call("abcdefgh1", "get_weather", '{"city": "Paris", "days": 2}'), call("abcdefgh2", "now", "{}")]), T(content="sunny", tool_call_id="abcdefgh1"),
                   T(content="12 345", tool_call_id="abcdefgh2"), A(content="It is sunny."), U(content="and today?")], None, [tool, bare]),
        "thought and called": ([U(content="weather?"), A(content=[ThinkChunk(thinking="about it")], tool_calls=[call("abcdefgh1", "get_weather", '{"city": "Paris"}')]), T(content="warm", tool_call_id="abcdefgh1")], "high", [tool]),
        "pictures": ([U(content=[TextChunk(text="What is in it?"), ImageChunk(image=pic(60, 40)), TextChunk(text="and in"), ImageChunk(image=pic(28, 28))])], None, None),
        "a large picture": ([U(content=[ImageChunk(image=pic(3000, 1111)), TextChunk(text="What?")])], None, None),
        "a line": ([U(content=[ImageChunk(image=pic(4000, 3)), TextChunk(text="What?")])], None, None)}
    for name, (m, effort, tools) in talks.items():
        kw = {} if effort is None else {"reasoning_effort": effort}
        r = t.encode_chat_completion(ChatCompletionRequest(messages=m, tools=tools, **kw))
        cases.append({"name": name, "effort": effort, "ids": r.tokens, "pictures": [[i.shape[2], i.shape[1]] for i in r.images]})
    json.dump(cases, open(out + "/nemochonk_prompts.json", "w"))
    for c in cases: print(c["name"], len(c["ids"]), c["pictures"], t.decode(c["ids"], special_token_policy="keep")[:330].replace("\n", "\\n") if len(c["ids"]) < 400 else "")


main(sys.argv[1])
