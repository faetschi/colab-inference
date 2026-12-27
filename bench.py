#!/usr/bin/env python3
"""Measure a running OpenAI-compatible server. Started by `colab-llm bench`.

Every agent gets its own document of --context tokens with a code hidden in the middle and one at the end, all at
the same time. A second question then shows whether the server reuses the context it has already read.
"""
import argparse, json, random, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

TASKS = ("Write a Python LRU cache with tests.", "Explain TCP congestion control step by step.",
         "Compare B-trees and LSM-trees for a write-heavy database.")
WORDS = "river stone paper cloud engine garden silver market winter orange signal harbor violet candle".split()


def chat(args, messages, max_tokens):
    """Token counts come from the server, because one streamed piece can hold several tokens."""
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{args.url}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, first, text, usage = time.monotonic(), None, "", {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                d = choice.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                if piece:
                    first = first or time.monotonic()
                    text += piece
    end = time.monotonic()
    out = usage.get("completion_tokens", 0)
    return {"first": (first or end) - start, "speed": (out - 1) / (end - first) if first and end > first else 0,
            "start": start, "end": end, "out": out, "in": usage.get("prompt_tokens", 0), "text": text,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}


def together(n, job):
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(job, range(n)))


def document(words):
    codes = [f"{random.randrange(10**8):08d}" for _ in range(2)]
    text = random.choices(WORDS, k=words)
    text.insert(words // 2, f". The middle code is {codes[0]}. ")
    # The random start keeps an earlier run's cached text from being reused.
    return f"Document {random.random()}. " + " ".join(text) + f" . The end code is {codes[1]}.", codes


def main():
    p = argparse.ArgumentParser(prog="colab-llm bench", description=__doc__)
    for name in ("url", "model", "log"):
        p.add_argument(name, help=argparse.SUPPRESS)
    p.add_argument("--context", type=int, default=2000, help="tokens per agent (default 2000)")
    p.add_argument("--agents", type=int, default=1, help="agents at the same time (default 1)")
    args = p.parse_args()

    ask = lambda text: [{"role": "user", "content": text}]
    speeds = [r["speed"] for _ in range(2) for r in (chat(args, ask(t), 512) for t in TASKS)]
    rs = together(args.agents, lambda i: chat(args, ask(TASKS[i % len(TASKS)]), 512))
    total = sum(r["out"] for r in rs) / (max(r["end"] for r in rs) - min(r["start"] for r in rs))

    per_word = chat(args, ask(document(2000)[0]), 1)["in"] / 2000
    docs = [document(int(args.context / per_word)) for _ in range(args.agents)]
    question = "\n\nWhat are the middle code and the end code? Answer with the two numbers only."
    read = together(args.agents, lambda i: chat(args, ask(docs[i][0] + question), 2048))
    again = together(args.agents, lambda i: chat(args, ask(docs[i][0] + question) + [
        {"role": "assistant", "content": " ".join(docs[i][1])}, {"role": "user", "content": "Repeat the end code."}], 2048))

    found = sum(code in r["text"] for r, (_, codes) in zip(read, docs) for code in codes)
    result = {
        "time": time.strftime("%Y-%m-%d %H:%M"), "model": args.model, "agents": args.agents,
        "context": min(r["in"] for r in read),
        "one_agent_tok_s": round(statistics.median(speeds), 1), "all_agents_tok_s": round(total, 1),
        "tok_s_at_context": round(statistics.median(r["speed"] for r in read), 1),
        "first_token_s": round(max(r["first"] for r in read), 1),
        "second_turn_first_token_s": round(max(r["first"] for r in again), 1),
        "reused": round(min(r["cached"] / max(r["in"], 1) for r in again), 3),
        "codes_found": f"{found}/{2 * args.agents}",
    }
    with open(args.log, "a") as f:
        f.write(json.dumps(result) + "\n")
    for key, value in result.items():
        print(f"{key:26} {value}")


if __name__ == "__main__":
    main()
