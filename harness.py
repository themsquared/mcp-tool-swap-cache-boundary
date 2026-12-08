#!/usr/bin/env python3
"""Measure whether a local inference server's prompt cache survives a mid-
conversation MCP tool-set change, and contrast it with a same-shape change
that leaves the earlier prefix untouched.

Google's Gemini API shipped mid-conversation `system_input` steps (Dec 3,
2026) that append a new system instruction or swap function tools without
re-processing the existing prompt prefix -- but the launch post states tool
updates on that fast path "support function tools only, not MCP server
tools." This harness asks whether that is a Gemini-specific product choice
or an inference-engine-level cache boundary, using Ollama (backed by
llama.cpp) against the same shape of change.

Three scenarios per trial, each against a locally running Ollama server:

  A. COLD            -- fresh generation, "docs" MCP tool-set system prompt
                         plus one user turn. No `context` passed: this is a
                         full prompt evaluation with nothing to reuse.
  B. CONTEXT_CONTINUE -- the SAME conversation continues: Ollama's `context`
                         token array returned by A is passed back, with only
                         a new trailing user turn appended. The engine can
                         reuse the cached state for every token already in
                         `context` and evaluate just the new turn. This is
                         the shape of Gemini's `system_input` function-tool
                         path: the existing prefix is untouched, something
                         new is appended after it.
  C. SWAPPED_MCP      -- a fresh generation (no `context` passed) using the
                         SAME first user turn as A, but with the "infra" MCP
                         tool-set system prompt swapped in for "docs" --
                         same approximate prompt length, different content
                         from the first token. This is the shape of an MCP
                         server's tool list changing mid-session: there is
                         no API-level continuation path for it, so the
                         request starts a fresh context like A did.

If engine-level prefix caching explains Google's "function tools only, not
MCP server tools" line, B should evaluate far fewer prompt tokens (or far
faster, for the same tokens) than A and C, while C should cost about the
same as a cold start -- regardless of it covering the same user turn as A.

Usage:
    python3 harness.py --model qwen3.8 --trials 3
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

OLLAMA_URL = "http://localhost:11434/api/generate"
TOOL_SETS = Path(__file__).parent / "lib" / "tool_sets"

USER_TURNS = [
    "Find the onboarding doc for new hires and summarize it in one sentence.",
    "Look up the API rate-limit policy and summarize it in one sentence.",
    "Find the incident postmortem template and summarize it in one sentence.",
]
FOLLOWUPS = [
    "Now also check whether that doc links a deploy runbook.",
    "Now also check whether that policy has a documented appeals process.",
    "Now also check whether that template requires a named owner.",
]


def load_system_prompt(name: str) -> str:
    path = TOOL_SETS / f"{name}_system_prompt.txt"
    if not path.exists():
        sys.exit(f"missing {path}; run: python3 lib/generate_tool_sets.py")
    return path.read_text()


def call(model: str, prompt: str, context: Optional[list] = None, num_predict: int = 20) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": num_predict, "temperature": 0},
    }
    if context is not None:
        payload["context"] = context
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read())
    except urllib.error.URLError as e:
        sys.exit(f"Ollama request failed: {e}. Is `ollama serve` running and is the model pulled?")
    wall_s = time.monotonic() - t0
    return {
        "prompt_eval_count": body.get("prompt_eval_count", 0),
        "prompt_eval_duration_ms": body.get("prompt_eval_duration", 0) / 1e6,
        "eval_count": body.get("eval_count", 0),
        "eval_duration_ms": body.get("eval_duration", 0) / 1e6,
        "wall_s": round(wall_s, 3),
        "context": body.get("context"),
        "response": body.get("response", ""),
    }


def run_trial(model: str, i: int) -> dict:
    sys_docs = load_system_prompt("docs")
    sys_infra = load_system_prompt("infra")
    user1 = USER_TURNS[i % len(USER_TURNS)]
    user2 = FOLLOWUPS[i % len(FOLLOWUPS)]

    # A: cold generation on the "docs" MCP tool set, no context to reuse
    prompt_a = f"{sys_docs}\n\nUser: {user1}\nAssistant:"
    a = call(model, prompt_a)

    # B: continue via Ollama's `context` handle -- same tool set, prefix
    # reused, only the new trailing turn is new to the engine. This is the
    # function-tool "system_input append" shape.
    prompt_b = f"\nUser: {user2}\nAssistant:"
    b = call(model, prompt_b, context=a["context"])

    # C: fresh generation (no context reuse), same first user turn as A, but
    # the MCP tool set swapped from "docs" to "infra". This is the MCP
    # tool-set-swap shape Google's blog excludes from the cache-safe path.
    prompt_c = f"{sys_infra}\n\nUser: {user1}\nAssistant:"
    c = call(model, prompt_c)

    for d in (a, b, c):
        d.pop("context", None)
    return {"A_cold": a, "B_context_continue": b, "C_swapped_mcp_toolset": c}


def summarize(trials: list[dict]) -> dict:
    out = {}
    for key in ("A_cold", "B_context_continue", "C_swapped_mcp_toolset"):
        counts = [t[key]["prompt_eval_count"] for t in trials]
        durs = [t[key]["prompt_eval_duration_ms"] for t in trials]
        out[key] = {
            "trials": len(trials),
            "prompt_eval_count_mean": round(statistics.mean(counts), 1),
            "prompt_eval_duration_ms_mean": round(statistics.mean(durs), 1),
            "prompt_eval_count_each": counts,
            "prompt_eval_duration_ms_each": [round(d, 1) for d in durs],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    print(f"model={args.model} trials={args.trials}")
    # Warm the model into memory AND pay any one-time first-long-prompt cost
    # (weight load, kernel/graph compile) before any measured trial. A short
    # "say hello" warm-up isn't enough: the first full-length (~3000 token)
    # prompt after model load is itself slow for reasons unrelated to prefix
    # caching, and that cost must not land inside trial 1's A or C call.
    print("warming model (short call)...")
    call(args.model, "Say hello in one word.", num_predict=5)
    print("warming model (full-length prompts on both tool sets, discarded)...")
    # Warm up BOTH tool sets' prefixes once each, so neither A (docs) nor C
    # (infra) gets an unfair first-long-prompt penalty/break relative to the
    # other -- isolating "fresh eval" vs "context-continued eval" as the only
    # remaining variable between A/C and B.
    call(args.model, f"{load_system_prompt('docs')}\n\nUser: warmup query, ignore.\nAssistant:", num_predict=5)
    call(args.model, f"{load_system_prompt('infra')}\n\nUser: warmup query, ignore.\nAssistant:", num_predict=5)

    trials = []
    for i in range(args.trials):
        print(f"trial {i + 1}/{args.trials}...")
        trials.append(run_trial(args.model, i))

    summary = summarize(trials)
    Path(args.out).write_text(json.dumps({"model": args.model, "summary": summary, "raw_trials": trials}, indent=2))

    print("\n--- summary (mean over trials) ---")
    print(f"{'scenario':<24}{'prompt_eval_count':<20}{'prompt_eval_duration_ms':<24}")
    for key, s in summary.items():
        print(f"{key:<24}{s['prompt_eval_count_mean']:<20}{s['prompt_eval_duration_ms_mean']:<24}")
    speedup = summary["A_cold"]["prompt_eval_duration_ms_mean"] / summary["B_context_continue"]["prompt_eval_duration_ms_mean"]
    print(f"\nB vs A speedup: {speedup:.1f}x")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
