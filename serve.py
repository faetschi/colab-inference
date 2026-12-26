# Runs ON the Colab G4, sent there by `colab-llm start`. Settings arrive as environment variables.
# Stays in the foreground so the Colab kernel counts as busy while the API is in use.
import glob, os, shlex, shutil, subprocess

MODEL = os.environ["MODEL"]                       # qwen (vLLM), glm or deepseek (llama.cpp)
AGENTS = os.environ.get("AGENTS", "1")            # llama.cpp: requests served at once; they share CTX
CTX = os.environ.get("CTX", "65536")              # llama.cpp: context in tokens
EXTRA = shlex.split(os.environ.get("EXTRA", ""))  # llama.cpp: extra llama-server flags
LLAMA = "b13721"                                  # llama.cpp release; raise it for newer models

DISK = "/content/models"
# Port 18080 because Colab itself uses 8080 on the machine.


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise SystemExit(f"failed ({p.returncode}): {cmd}")


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]


# The models do not fit on the disk together, so switching drops the previous one.
for old in glob.glob(f"{DISK}/*"):
    if os.path.basename(old) != MODEL:
        shutil.rmtree(old)
os.environ["HF_HOME"] = f"{DISK}/{MODEL}"
sh("nvidia-smi --query-gpu=name,memory.total --format=csv && free -g && df -h /content")

if MODEL == "qwen":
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
       f"--reasoning-parser qwen4 --speculative-config '{spec}'")
    raise SystemExit

if not glob.glob("/content/llama/**/llama-server", recursive=True):
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
    sh("mkdir -p /content/llama")
    for f in (f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64"):
        sh(f"curl -fsSL {base}/{f}.tar.gz -o /tmp/l.tgz && tar xzf /tmp/l.tgz -C /content/llama")
server = one("/content/llama/**/llama-server")
libs = sorted({os.path.dirname(p) for p in glob.glob("/content/llama/**/*.so*", recursive=True)})
os.environ["LD_LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])

if MODEL == "deepseek":
    # 232 GB on a disk of about 253 GB, so vLLM's files have to go. Engram is read from disk while running.
    sh("rm -rf /content/vllm ~/.cache/uv")
    repo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    sh(f"hf download {repo} --include '*RCO-IQ1_M*.gguf' --include '*Engram-IQ4_NL.gguf' --local-dir {DISK}/deepseek")
    model = ["-m", one(f"{DISK}/deepseek/*IQ1_M-00001-of-*.gguf"), "--ple", one(f"{DISK}/deepseek/*Engram*.gguf"),
             "--temp", "1.0", "--top-p", "1.0"]
else:
    model = ["-hf", "unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL", "--no-mmproj"]

sh(shlex.join([server, *model, "--alias", MODEL, "--host", "127.0.0.1", "--port", "18080",
               "-c", CTX, "-np", AGENTS, "--kv-unified", *EXTRA]))
