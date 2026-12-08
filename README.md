# mcp-tool-swap-cache-boundary

On Dec 3 2026 Google shipped mid-conversation `system_input` steps in the Gemini
API: you can append a new system instruction or swap **function tools** mid-session
without invalidating the earlier prompt's cache. The [launch post][gemini-blog] has
one line worth sitting with:

> tool updates support function tools only, not MCP server tools.

The [HN thread][hn] (99 points, 36 comments) argued about whether the mechanism
itself was novel. Nobody asked *why MCP specifically is excluded*. This repo answers
that, and tries (honestly) to measure whether it costs anything locally.

**Write-up:** https://webofmike.com/gemini-mid-conversation-mcp-cache-gap/

## The structural answer (verified against the spec)

Gemini's fast path works because the request carries a **diff**: `added_tools` and
`removed_tools` fields on the `system_input` step, applied in a fixed order
(removals first), while the top-level `tools` field stays byte-identical every turn.

MCP has no equivalent diff format. The spec defines exactly one signal for "the tool
list changed": [`notifications/tools/list_changed`][mcp-tools-spec]. That notification
carries **no tool data**. It only tells the client its cached `tools/list` result is
stale and to call `tools/list` again, rebuilding the whole list from scratch. There is
no `added_tools`/`removed_tools` equivalent anywhere in the spec. A client literally
has no format to express "these three tools were added, that one was removed" --
only "the list you have is wrong, re-fetch all of it."

That is a real, protocol-level reason Gemini's new path can't extend to MCP tools,
independent of any one vendor's caching implementation.

## Does the swap actually cost anything at inference time?

I tried to measure it. `harness.py` builds two distinct ~9,000-token MCP-style tool
lists (`docs` and `infra`, same shape, 60 tools each, see `lib/generate_tool_sets.py`)
and runs three scenarios against a local Ollama server:

- **A. COLD** -- fresh generation, `docs` tool-set system prompt, one user turn, no
  `context` passed.
- **B. CONTEXT_CONTINUE** -- the same conversation continues: Ollama's `context`
  token array from A is passed back, with only a new trailing user turn appended.
  This is the shape of Gemini's function-tool path: the prefix is untouched,
  something new is appended after it.
- **C. SWAPPED_MCP** -- a fresh generation (no `context` reuse) with the same first
  user turn as A, but the `infra` tool-set system prompt swapped in for `docs`. Same
  approximate prompt length, different content from the first token. This is the
  shape of an MCP server's tool list changing mid-session.

### Honest result

```
model=qwen3:4b, 4 trials, ~8,900-8,945 prompt tokens per call

scenario                prompt_eval_count    prompt_eval_duration_ms (per trial)
A_cold                  8898.5               6337.3, 321.9, 294.1, 312.9
B_context_continue      8944.2               296.9, 328.3, 394.2, 296.6
C_swapped_mcp_toolset   8898.5               323.1, 340.6, 300.4, 264.3
```

Full raw data: [`results.json`](results.json).

Trial 1's `A_cold` call paid a one-time ~6s tax (first substantial prompt after model
load, even after a dedicated warm-up call -- see `harness.py`'s comments on this).
Every call after that, in every scenario, including fresh "swapped tool set" calls
with no `context` reuse, finished in roughly the same 260-400ms band.

**I could not reproduce a reliable per-request speed penalty for a swapped MCP
tool-set prompt versus a context-continued one, at this model and prompt size.**

That's a real result, not a hedge: at ~9,000 tokens, a 4B-parameter model on a single
local GPU evaluates a prompt fast enough that whatever cache mechanics Ollama/llama.cpp
apply underneath don't show up as a measurable wall-clock difference between a cache-hit
and a cache-miss shaped request. This local setup is architecturally nothing like
Gemini's or Anthropic's hosted, multi-tenant prompt caching, which persists across
independent API calls over minutes, runs at far larger scale, and is billed as a
separate token category specifically because reprocessing has a real cost on their
infrastructure. A null result here says the local reproduction isn't sensitive enough
to see that cost, not that the cost doesn't exist for Google.

## What actually holds regardless of hardware

The protocol fact from the first section doesn't depend on any benchmark: MCP gives
clients no tool-diff format, so no vendor can offer an MCP-equivalent of
`added_tools`/`removed_tools` without the MCP spec itself growing one. If you're
building an agent that swaps MCP servers or tool sets mid-conversation, assume a full
`tools/list` re-fetch and re-serialization every time, the same as any other early-prompt
change. If latency or cache-hit rate matters, group MCP tool-set changes at session
boundaries instead of mid-conversation -- the protocol doesn't give you a cheaper path
today.

## Reproduce it

Needs [Ollama](https://ollama.com) running locally.

```bash
git clone https://github.com/themsquared/mcp-tool-swap-cache-boundary
cd mcp-tool-swap-cache-boundary
python3 lib/generate_tool_sets.py
ollama pull qwen3:4b
python3 harness.py --model qwen3:4b --trials 4
```

`harness.py` has no third-party dependencies (stdlib `urllib` only). It prints a
summary table and writes the raw per-trial numbers to `results.json`.

## Repo layout

- `lib/generate_tool_sets.py` -- deterministically builds the two ~9,000-token
  MCP-style tool schema sets (`docs`, `infra`) used as the two "MCP server" tool
  lists.
- `harness.py` -- runs the A/B/C scenarios against a local Ollama server and
  summarizes prompt-eval token counts and durations.
- `results.json` -- the raw, validated output from the run reported above.

[gemini-blog]: https://blog.google/innovation-and-ai/technology/developers-tools/gemini-api-mid-conversation-updates/
[hn]: https://news.ycombinator.com/item?id=50785466
[mcp-tools-spec]: https://modelcontextprotocol.io/specification/latest/server/tools

## Topics

`mcp` `model-context-protocol` `ai-gateways` `ai-agents` `prompt-caching` `gemini-api` `kubernetes`
