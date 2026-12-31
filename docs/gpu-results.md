# GPU results

Which Colab GPUs we got, and how Qwen4-35B-A3B ran on them. Updated when a GPU gives a new result.

| GPU (memory) | Got a machine? | Model and engine | Chat | Pi tool call | Speed (one agent) | Units used |
|---|---|---|---|---|---|---|
| T4 (15 GB) | Yes, 30 Dec | IQ2_XXS (very compressed), llama.cpp | ✅ | ✅ with `--thinking low` | 7 tok/s | 1.30 |
| L4 (23 GB) | Yes, 31 Dec | Q3_K_XL (compressed), llama.cpp | ✅ | ✅ | 63 tok/s | 0.61 |
| A100 (40 GB) | No: none free, 31 Dec | Q5_K_XL, llama.cpp | | | | 0 |
| G4 (96 GB) | No: none free, 26 to 31 Dec | FP8, vLLM | | | | 0 |
| H100 | Not in our plan | | | | | |

- Speed is for short prompts, from `colab-llm bench`.
- L4 with 2 agents and 29,000 tokens each: 29 s to the first answer, 3 s for the next, all hidden codes found (4 of 4). Ready about 3 minutes after the start.
- T4 with the same test: 270 s to the first answer.
- To add a row: `colab-llm start qwen --gpu L4`, `colab-llm pi`, `colab-llm bench`, `colab-llm stop`.
