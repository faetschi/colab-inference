# Runs ON the Colab GPU, sent there by `colab-llm start`. Settings arrive as environment variables.
# Stays in the foreground so the Colab kernel counts as busy while the API is in use.
import glob, os, re, shlex, shutil, subprocess, threading, time, urllib.request

MODEL = os.environ["MODEL"]                       # qwen (vLLM), deepseek (Strata), glm or deepseek-llama (llama.cpp)
AGENTS = os.environ.get("AGENTS", "1")            # not for vLLM: requests served at once
CTX = os.environ.get("CTX") or ("262144" if MODEL == "deepseek" else "65536")  # Strata: per agent, llama.cpp: shared
EXTRA = shlex.split(os.environ.get("EXTRA", ""))  # extra flags for the engine; they win over the ones below
IDLE = int(os.environ.get("IDLE", "15"))          # minutes without requests before the GPU is released; 0 = never
LLAMA = "b13837"                                  # llama.cpp release; raise it for newer models
STRATA = "v0.2.44"
GPU = os.environ.get("GPU", "G4")
# Smaller cards run qwen on llama.cpp: a compressed build that fits, with its large lookup table left in RAM.
# T4 also keeps the experts of 18 layers in RAM.
SMALL = {"T4": ("UD-IQ2_XXS", ["--n-cpu-moe", "18"]), "L4": ("UD-Q3_K_XL", []), "A100": ("UD-Q5_K_XL", [])}

DISK = "/content/models"
# Port 18080 because Colab itself uses 8080 on the machine.


JOB = None                              # the command sh() is running
RUN = globals().get("RUN", 0) + 1       # the kernel outlives this script, so a newer run retires the older watcher


def activity(metrics, before):
    """(was the engine used since the last look?, its counters now)"""
    now = re.findall(r"^(?:llamacpp:(?:prompt_tokens|tokens_predicted)_total|"
                     r"vllm:(?:prompt|generation)_tokens_total)\b.* (\S+)$", metrics, re.M)
    running = re.findall(r"^(?:llamacpp:requests_processing|vllm:num_requests_running)\b.* (\S+)$", metrics, re.M)
    # No counters means the engine renamed them: keep the GPU rather than cut off someone's work.
    return not now or now != before or any(float(x) for x in running), now


def watch(run):
    from google.colab import runtime
    last, counters = time.time(), None
    while run == RUN:
        try:
            # Strata answers in JSON unless asked for text, and then uses vLLM's names.
            ask = urllib.request.Request("http://127.0.0.1:18080/metrics", headers={"Accept": "text/plain"})
            with urllib.request.urlopen(ask, timeout=10) as r:
                used, counters = activity(r.read().decode(), counters)
        except OSError:
            used = JOB is not None and JOB.poll() is None  # still installing, downloading or loading
        if used:
            last = time.time()
        elif time.time() - last > IDLE * 60:
            print(f"Idle for {IDLE} minutes: releasing the GPU.", flush=True)
            try:
                runtime.unassign()
            except Exception as e:
                print("Release failed, trying again:", e, flush=True)
        time.sleep(20)


def sh(cmd):
    global JOB
    print("$", cmd, flush=True)
    p = JOB = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"failed ({p.returncode}): {cmd}")


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]


if IDLE:
    threading.Thread(target=watch, args=(RUN,), daemon=True).start()

# The models do not fit on the disk together, so switching drops the previous one.
for old in glob.glob(f"{DISK}/*"):
    if os.path.basename(old) != MODEL:
        shutil.rmtree(old)
os.environ["HF_HOME"] = f"{DISK}/{MODEL}"
sh("nvidia-smi --query-gpu=name,memory.total --format=csv && free -g && df -h /content")

if MODEL == "qwen" and GPU == "G4":
    # Own venv, so vLLM's torch does not fight Colab's.
    sh("pip install -q uv && uv venv -q --allow-existing /content/vllm && "
       "uv pip install -q -p /content/vllm/bin/python 'vllm==0.36.0' && "
       "(/content/vllm/bin/vllm download-kernels || true)")  # optional speedup
    spec = ('{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,'
            '"draft_lm_head_quantization":"nvfp4"}')
    sh("VLLM_USE_RUST_FRONTEND=1 /content/vllm/bin/vllm serve Qwen/Qwen4-35B-A3B-FP8 --served-model-name qwen "
       "--host 127.0.0.1 --port 18080 --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 "
       "--max-model-len auto --disable-flashinfer-autotune --kv-cache-dtype nvfp4 "
       "--attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen4 "
       f"--reasoning-parser qwen4 --speculative-config '{spec}' {shlex.join(EXTRA)}")
    raise SystemExit

if MODEL == "deepseek":
    # 223 GB on a disk of about 253 GB, so vLLM's files have to go.
    sh("rm -rf /content/vllm ~/.cache/uv")
    feed = f"https://github.com/Niko1221/Strata/releases/download/{STRATA}"
    sh(f"curl -fsSL {feed}/install.sh -o /tmp/strata.sh && STRATA_FEED={feed} sh /tmp/strata.sh")
    repo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    sh(f"hf download {repo} --include '*RCO-IQ1_S*.gguf' --include '*Engram-IQ4_NL.gguf' --include 'dspark-*.gguf' "
       f"--local-dir {DISK}/deepseek")
    strata = os.path.expanduser("~/.local/bin/strata")
    sh(shlex.join([strata, "launch", "--family", "deepseek41", "--model", "GSQ-RCO-IQ1_S",
                   "--model-path", f"{DISK}/deepseek", "--context", CTX, "--parallel", AGENTS, "--vision", "off",
                   "--port", "18080", "--feed", feed, "--yes", "--no-tui", *EXTRA]))
    # Strata serves in the background; wait here so that the kernel stays busy.
    sh("while curl -sf -m 60 http://127.0.0.1:18080/v1/models >/dev/null; do sleep 15; done; echo 'Strata stopped'; exit 1")

if not glob.glob("/content/llama/**/llama-server", recursive=True):
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
    sh("mkdir -p /content/llama")
    for f in (f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64"):
        sh(f"curl -fsSL {base}/{f}.tar.gz -o /tmp/l.tgz && tar xzf /tmp/l.tgz -C /content/llama")
server = one("/content/llama/**/llama-server")
libs = sorted({os.path.dirname(p) for p in glob.glob("/content/llama/**/*.so*", recursive=True)})
os.environ["LD_LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])

if MODEL == "deepseek-llama":
    # 232 GB on a disk of about 253 GB, so vLLM's files have to go. Engram is read from disk while running.
    sh("rm -rf /content/vllm ~/.cache/uv")
    repo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    sh(f"hf download {repo} --include '*RCO-IQ1_M*.gguf' --include '*Engram-IQ4_NL.gguf' --local-dir {DISK}/{MODEL}")
    model = ["-m", one(f"{DISK}/{MODEL}/*IQ1_M-00001-of-*.gguf"), "--ple", one(f"{DISK}/{MODEL}/*Engram*.gguf"),
             "--temp", "1.0", "--top-p", "1.0"]
elif MODEL == "qwen":
    quant, offload = SMALL[GPU]
    model = ["-hf", f"unsloth/Qwen4-35B-A3B-GGUF:{quant}", "--no-mmproj", "--load-mode", "mmap", "--lazy-mode", "on",
             "-ot", "per_layer_token_embd=CPU", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", *offload]
else:
    model = ["-hf", "unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL", "--no-mmproj"]

sh(shlex.join([server, *model, "--alias", MODEL, "--host", "127.0.0.1", "--port", "18080",
               "-c", CTX, "-np", AGENTS, "--kv-unified", "--metrics", *EXTRA]))
