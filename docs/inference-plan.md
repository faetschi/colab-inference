# Inference improvement plan

Written 27 December 2026. **Goal:** several coding agents at once, each with the largest context that works, on one Colab G4 (96 GB GPU memory, about 176 GB RAM, about 253 GB disk).

Nothing here has been measured on our G4 yet. Numbers marked *calculated* are ours; the rest come from the linked sources.

## Decision

| Use | Model and engine | Why |
|---|---|---|
| **Several agents, long context** | Qwen4-35B-A3B on **vLLM** (what we have) | Fits on the GPU, with room for roughly 5 to 6 million tokens of context in total (*calculated*) |
| **Strongest model, 1 to 4 agents** | DeepSeek-V4.1-Flash-1214 on **Strata** (new) | Only engine found with published 1214 speeds on one RTX PRO 6000 that also fits Colab's disk and RAM |

Strata is a separate engine, not a vLLM add-on. Both offer an OpenAI-compatible API, so Pi works the same way.

## What the public recipes show

| Recipe, one RTX PRO 6000 | Published result | Evidence | Fits our G4? |
|---|---|---|---|
| [vLLM recipe for Qwen4](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000) | None | Official command, no numbers | Yes. `serve.py` already uses it |
| [Qwen4 FP8 on vLLM](https://llamaperf.com/model/qwen4/rtx-pro-6000-blackwell) | 234 tok/s, and 256 tok/s with 245K tokens in context | One user's run, no command | Yes |
| Same page, hosted service | About 1,280 tok/s total for 32 requests | Operator's own statistics | Yes |
| [Strata 0.2.39, DeepSeek 1214](https://github.com/Niko1221/Strata/releases/tag/v0.2.39) | 1.5-bit: 81 tok/s, or 117 to 211 with its draft model. 1.25-bit: 188 tok/s total for 8 requests | Measured by the engine's authors | Yes, with the 1.5-bit files |
| [Tandem-vLLM, DeepSeek 1214](https://huggingface.co/ewhacc/DeepSeek-V4.1-Flash-1214-Tandem-VQ2) | 81 to 90 tok/s | Measured by its authors | **No.** Needs 314 GB disk and 256 GB RAM |
| Unsloth, [Qwen4](https://unsloth.ai/docs/models/qwen4) and [DeepSeek](https://unsloth.ai/docs/models/deepseek-v4.1-flash.md) | None | llama.cpp guides only, no vLLM recipe | Not applicable |

No source gives a complete, independently repeated recipe for this card, so we have to measure.

## How much context fits

**Qwen4.** vLLM stores the context in a compact 4-bit format the model was trained for. That takes about 6 KB per token (*calculated* from the model config). After the weights, about 35 to 43 GB is left. In theory that is 5 agents with the full 1M tokens each, or 20 with 256K. `--max-model-len auto` already picks the largest window that fits.

**DeepSeek on Strata.** Strata lists up to 1M tokens on cards of 24 GB or more. Start at 256K and stop at 512K for now: with the draft model on, a [reported bug](https://github.com/Niko1221/Strata/issues/11842) hangs at about 587K. More context also leaves less GPU memory for the model, which makes it slower.

Long context costs time as well. A new 250K-token prompt takes 10 seconds or more to read, so reusing earlier context (step 1) matters more than raw speed.

## Steps

Method from the [inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill): change one thing, compare it with a run before and after, keep it only if it wins and the output is still correct. One reduction to save units: 6 samples for each setting, and only the settings below.

### 1. Qwen4 on vLLM: baseline, then tune (one session, about 12 units)

1. Start with today's settings. Record the context size and memory that vLLM logs at start.
2. Measure 1, 4 and 8 requests at 2K, 64K and 256K tokens: speed, time to first token, startup time.
3. **Check that context is reused.** Send a second turn and confirm `cached_tokens` is above 0. This can be off without warning for models of this type, and then every agent turn reads the whole chat again.
4. Try 2 draft tokens instead of 3. The two fastest public runs use 2.
5. Only if agents push each other's context out: let vLLM keep old context in the 176 GB of RAM.
6. Send one warm-up request before printing `Ready`. In our T4 test a first answer took about a minute.

### 2. DeepSeek on Strata (one session, about 15 units)

1. Add `MODEL=deepseek` on Strata 0.2.44 and keep llama.cpp as the fallback.
2. **Use the 1.5-bit files (IQ1_S).** With the lookup table and draft model they need 223 GB. Our current 1.75-bit files would need 240 GB, too close to the disk limit. The authors measured 98.9% of the original's benchmark score.
3. **Keep the 111 GB lookup table in RAM.** Another project measured [14 MB/s](https://github.com/incredible404-rgb/colab-gpu-llm-service/blob/main/references/qwen38-flash-next-strata-g4.md) for direct reads from Colab's disk. The same notes describe Strata misreading Colab's memory limits, so check for that first.
4. Make auto-stop understand Strata. Today it would see an unknown engine as busy and **never release the GPU**.
5. Test 1, 2 and 4 agents at 256K, then 1 agent at 512K, with the draft model on and off.

### 3. Decide

- Keep Strata if it runs at 40 tok/s or more for one agent at 256K and passes the checks. Otherwise keep llama.cpp for DeepSeek.
- Write the winning settings into `serve.py` and the results into this file.

## Checks before a setting becomes the default

- It finds a hidden fact at 50% and at 100% of the context size.
- Pi completes a task that needs a tool call.
- The planned number of agents runs at full context at the same time, without errors or running out of memory.
- Auto-stop still releases the GPU.

## Not planned

- **Tandem-vLLM** and plain vLLM for DeepSeek: they do not fit this machine.
- **GLM-5.3-Flash tuning:** after the two models above.
- **Custom GPU code:** settings first.
