# colab-inference

Run a large open model on a Google Colab **G4** (RTX PRO 6000, 96 GB) and use it on your own machine as an OpenAI-compatible API. It uses the Colab units included in Google AI Pro or Ultra.

## Prerequisites

1. **Google AI Pro or Ultra** (or Colab Pro / Pro+). This pays for the GPU.
2. **Linux, or Windows with WSL.** To get WSL, run `wsl --install -d Ubuntu` in PowerShell.
3. **A free Google Cloud project** with the [Colaboratory API](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) enabled, on the same Google account. No billing needed. The installer asks for its project ID.

That's all. You don't need your own GPU or disk space for the models. The installer sets up the rest and tells you if something is missing.

## Install (WSL or Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/faetschi/colab-inference/main/install.sh | bash
```

It installs Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) and the [Pi](https://pi.dev) coding agent, then walks you through Google sign-in, model choice and start.

## Use

```bash
colab-llm               # guided start
colab-llm start qwen    # start, or switch model
colab-llm start qwen --gpu L4   # a smaller GPU: T4, L4 or A100
colab-llm pi            # coding agent on the running model
colab-llm status        # what is running, units left
colab-llm logs
colab-llm bench         # measure speed, context reuse and recall
colab-llm stop          # release the GPU
```

Any other client: base URL `http://localhost:8080/v1`, any API key, and the model name that `colab-llm status` shows.

| Model | What runs | Engine | Download (to Colab) |
|---|---|---|---|
| `qwen` | Qwen4-35B-A3B FP8 | vLLM | 60 GB |
| `deepseek` | DeepSeek-V4.1-Flash-1214, 1.5-bit | [Strata](https://github.com/Niko1221/Strata) | 223 GB |
| `glm` | GLM-5.3-Flash, 2-bit | llama.cpp | 109 GB |
| `deepseek-llama` | DeepSeek-V4.1-Flash-1214, 1.75-bit | llama.cpp | 232 GB |

Start with `qwen`: it is the smallest download, fits fully on the GPU, and vLLM handles several agents at once.

## Know before you start

- **Units:** a G4 uses about 10 to 12 units per hour. Google AI Pro includes 200 a month. Downloads count too.
- **Automatic stop:** after 15 minutes without requests the GPU is released, even if your PC is off. Change it with `IDLE=60 colab-llm start qwen`, or `IDLE=0` for never. Still run `colab-llm stop` when you are done, to save those minutes.
- **G4s are often unavailable,** and Google has at times limited them to higher plans. `colab-llm` sends one request through Colab's official API and tells you if Google has none free (`NO_RUNTIMES`). Try again in a few hours, not over and over: users report blocked accounts.
- **Models never touch your disk.** They download straight to the Colab machine's temporary cloud disk (about 250 GB on a G4), over Google's connection. Your PC only holds the small tools.
- **Everything on the Colab machine is deleted** when it stops, so each new start downloads again.

Status: the launch, tunnel, API, Pi and automatic stop were tested on a Colab T4 and L4 ([results](docs/gpu-results.md)). The models above have not been run on a G4 yet.

More: [setup guide](docs/guide.md), [GPU results](docs/gpu-results.md), [inference improvement plan](docs/inference-plan.md)
