#!/usr/bin/env python3
"""Chat template oracle (M5.4): renders the same cases as tools/chat_golden.cpp
through jinja2 + the REAL GGUF-embedded template, with the {generation}
custom tag stripped (it's a llama.cpp serving hook, not part of the text).

Usage:
  python3 chat_golden.py <template.jinja> [--write-golden DIR]

Output format matches the C++ tool: ===CASE i name=== ... ===END i===.
With --write-golden, writes each case to DIR/chat_case_i.txt (frozen
regression goldens used by tests/test_chat_template).
"""
import os
import re
import sys

import jinja2

CASES = [
    # (name, messages, opts)
    ("basic_user", [{"role": "user", "content": "Hello!"}], {}),
    ("system_user", [{"role": "system", "content": "You are helpful."},
                     {"role": "user", "content": "Hi"}], {}),
    ("multi_turn", [{"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello", "reasoning_content": "thinking about it"},
                    {"role": "user", "content": "bye"}], {}),
    ("thinking_off", [{"role": "user", "content": "2+2?"},
                      {"role": "assistant", "content": "4", "reasoning_content": "some reasoning"}],
     {"enable_thinking": False}),
    ("effort_low", [{"role": "user", "content": "hey"}], {"reasoning_effort": "low"}),
    ("no_gen_prompt", [{"role": "user", "content": "q"},
                       {"role": "assistant", "content": "a", "reasoning_content": "r"}],
     {"add_generation_prompt": False}),
    ("preserve_off", [{"role": "user", "content": "u1"},
                      {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
                      {"role": "user", "content": "u2"},
                      {"role": "assistant", "content": "a2", "reasoning_content": "r2"}],
     {"preserve_thinking": False, "add_generation_prompt": False}),
    ("tool_call", [{"role": "user", "content": "weather?"},
                   {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "get_weather",
                                                 "arguments": {"city": "Berlin"}}}]},
                   {"role": "tool", "content": "sunny, 22C", "tool_call_id": "call_1"}], {}),
    ("developer_role", [{"role": "developer", "content": "dev rules"},
                        {"role": "user", "content": "x"}], {}),
    ("unicode", [{"role": "user", "content": "你好 🎉\nsecond line"}], {}),
]


def render(env, template_src, messages, opts):
    # The {generation}...{endgeneration} block is a llama.cpp serving hook;
    # strip it so jinja2 can parse and the rendered text matches the model's
    # expected prompt (the block contents are emitted verbatim anyway).
    src = re.sub(r"\{%-?\s*generation\s*-?%\}", "", template_src)
    src = re.sub(r"\{%-?\s*endgeneration\s*-?%\}", "", src)
    t = env.from_string(src)
    kwargs = {
        "messages": messages,
        "add_generation_prompt": opts.get("add_generation_prompt", True),
        "tools": [],
    }
    if "enable_thinking" in opts:
        kwargs["enable_thinking"] = opts["enable_thinking"]
    if "reasoning_effort" in opts:
        kwargs["reasoning_effort"] = opts["reasoning_effort"]
    if "preserve_thinking" in opts:
        kwargs["preserve_thinking"] = opts["preserve_thinking"]
    return t.render(**kwargs)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tpl_path = sys.argv[1]
    write_dir = None
    if "--write-golden" in sys.argv:
        write_dir = sys.argv[sys.argv.index("--write-golden") + 1]
        os.makedirs(write_dir, exist_ok=True)

    template_src = open(tpl_path, encoding="utf-8").read()
    env = jinja2.Environment(keep_trailing_newline=True)
    env.filters["items"] = lambda d: list(d.items()) if isinstance(d, dict) else d

    out = []
    for i, (name, messages, opts) in enumerate(CASES):
        text = render(env, template_src, messages, opts)
        out.append(f"===CASE {i} {name}===\n{text}\n===END {i}===\n")
        if write_dir:
            with open(os.path.join(write_dir, f"chat_case_{i}.txt"), "w", encoding="utf-8") as f:
                f.write(text)
    sys.stdout.write("".join(out))
    if write_dir:
        print(f"[wrote {len(CASES)} golden files to {write_dir}]", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())