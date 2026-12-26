# colab-inference

Run a large open model on a Google Colab **G4** (RTX PRO 6000, 96 GB) and use it on your own machine as an OpenAI-compatible API. It uses the Colab units included in Google AI Pro or Ultra.

## Install (WSL or Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/faetschi/colab-inference/main/install.sh | bash
```

It installs Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) and the [Pi](https://pi.dev) coding agent, then walks you through Google sign-in, model choice and start.

## Use

```bash
colab-llm               # guided start
colab-llm start qwen    # start, or switch model
colab-llm pi            # coding agent on the running model
colab-llm status        # what is running, units left
colab-llm logs
colab-llm stop          # release the GPU. Units are used until you do this
```

Any other client: base URL `http://localhost:8080/v1`, any API key, model name as below.

| Model | What runs | Engine | Download (to Colab) |
|---|---|---|---|
| `qwen` | Qwen4-35B-A3B FP8 | vLLM | 60 GB |
| `glm` | GLM-5.3-Flash, 2-bit | llama.cpp | 109 GB |
| `deepseek` | DeepSeek-V4.1-Flash-1214, 1.75-bit | llama.cpp | 232 GB |

Start with `qwen`: it is the smallest download, fits fully on the GPU, and vLLM handles several agents at once.

## Know before you start

- **Units:** a G4 uses about 10 to 12 units per hour. Google AI Pro includes 200 a month. Downloads count too.
- **G4s are often unavailable,** and Google has at times limited them to higher plans. A failed request costs nothing.
- **Models never touch your disk.** They download straight to the Colab machine's temporary cloud disk (about 250 GB on a G4), over Google's connection. Your PC only holds the small tools.
- **Everything on the Colab machine is deleted** when you stop it, so each new start downloads again.

Status: the launch, tunnel, API and Pi were tested on a Colab T4 with a small model. The three models above have not been run on a G4 yet.

More: [setup guide](docs/guide.md)
