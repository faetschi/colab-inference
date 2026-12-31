# Setup guide

## First run

1. Run the install command from the [README](../README.md) in a WSL or Linux terminal.
2. Open the link it prints, sign in with the Google account that has your AI plan, and paste the code back.
3. Pick a model. The first time, give your Google Cloud project ID (see the [README](../README.md#prerequisites)).
4. Wait for `Ready`, then run `colab-llm pi` or connect your own client.
5. Run `colab-llm stop` when you are done, and check that it lists no active sessions.

On WSL, keep one terminal open while you work. Windows shuts WSL down when it is idle, which closes the tunnel. The Colab machine keeps running until its automatic stop.

## Settings

Put these in front of `colab-llm start`:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 8080 | Local port. Also set it for `pi` and `status` |
| `IDLE` | 15 | Minutes without requests before the GPU is released. 0 turns this off |
| `AGENTS` | 1 | Requests served at once. `qwen` needs no setting. `deepseek` allows up to 8 |
| `CTX` | see right | Context in tokens. `deepseek`: 262144 **per agent**; 524288 is the next size. llama.cpp models: 65536 **shared** by all agents. `qwen` uses the largest that fits |
| `EXTRA` | | Extra flags for the engine: `vllm serve`, `strata launch` or `llama-server` |

```bash
AGENTS=4 CTX=131072 colab-llm start glm
AGENTS=2 colab-llm start deepseek                  # 2 agents with 256K each
CTX=524288 colab-llm start deepseek                # 1 agent with 512K
EXTRA="--fit off -ngl all --moe-cache-fit" colab-llm start glm   # may be faster
```

All models except `qwen` are larger than the GPU's memory, so part of them runs from normal RAM.

## Smaller GPUs

`--gpu T4`, `L4` or `A100` runs `qwen` only, on llama.cpp with a more compressed build. The other models need the G4.

```bash
colab-llm start qwen --gpu L4
```

## Measure

```bash
colab-llm bench                                   # speed with short prompts
colab-llm bench --context 250000 --agents 4       # 4 agents, each with its own 250,000 tokens
```

| Result | Meaning |
|---|---|
| `one_agent_tok_s`, `all_agents_tok_s` | Speed with short prompts: one request, and all agents added up |
| `tok_s_at_context` | Speed per agent with the full context loaded |
| `first_token_s`, `second_turn_first_token_s` | Longest wait for the first and second question |
| `reused` | Share of the second question's context that was not read again. Should be close to 1 |
| `codes_found` | Hidden codes the model found in the middle and at the end of the text |

Results are also added to `~/.local/state/colab-llm/bench.jsonl`.

## Problems

| You see | Do this |
|---|---|
| Fewer units than you expect | You may be signed in with another Google account. `colab logout`, then `colab-llm` to sign in again |
| `Missing ...` during install | `sudo apt install curl openssh-client python3 procps xz-utils` |
| Tunnel fails and your SSH key has a passphrase | The tunnel runs in the background and cannot ask for it. Load the key with `ssh-add` first |
| The API is gone after a break | The automatic stop released the GPU. `start` again, or raise `IDLE` |
| `no free G4 ... (NO_RUNTIMES)` | Google is sold out. Try again in a few hours, not over and over |
| `Google refused` | Read the reason. Usually the project ID is wrong or the API is not enabled: `colab-llm project` shows the ID |
| `does not answer yet` | `start` again, or `stop`. The machine uses units until you do |
| `A G4 is already running` | Another G4 is on your account, for example in a browser tab. Release it first |
| `The server stopped` | `colab-llm logs`, then `start` again (keeps the downloads) or `stop` |
| API stops answering | `colab-llm status`. If the session is still listed, run `start` with the same model |
| Port already answers | `PORT=8090 colab-llm start qwen` |
| `colab-llm` or `pi` not found | Open a new terminal |

## Add a model, e.g. GLM-5.4-Flash

Not released as of 26 December 2026. Once a GGUF exists:

1. In `serve.py`, change the `-hf` line to the new repo and quant, and raise `LLAMA` to a [release](https://github.com/ggml-org/llama.cpp/releases) that supports it.
2. Choose a file under about 85 GB to stay fully on the GPU. Up to about 200 GB can work, partly from RAM and slower.
3. Run `./install.sh` in your clone to install the change.

## Security

- The API listens only on your machine and reaches Colab through SSH. Keep it that way: Colab [does not allow](https://research.google.com/colaboratory/faq.html) unrelated web services.
- Without a desktop keyring (normal on WSL), your Colab login is stored unencrypted in `~/.local/share/python_keyring`, readable only by your user. `colab logout` removes it.
- Pi's `~/.pi/agent/models.json` gets one added provider, `colab`. Existing entries are kept.

## Uninstall

```bash
colab-llm stop; colab logout
uv tool uninstall google-colab-cli
rm -rf ~/.local/bin/colab-llm ~/.local/share/colab-llm ~/.local/state/colab-llm
```
