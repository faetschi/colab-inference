#!/usr/bin/env bash
# One-command setup for Linux and WSL:
#   curl -fsSL https://raw.githubusercontent.com/faetschi/colab-inference/main/install.sh | bash
set -euo pipefail

RAW=https://raw.githubusercontent.com/faetschi/colab-inference/main
APP=$HOME/.local/share/colab-llm
BIN=$HOME/.local/bin
CLI=google-colab-cli==0.8.1  # gpu.py uses its internals: test before raising
export PATH=$BIN:$HOME/.pi/agent/bin:$PATH

say() { printf '\n==> %s\n' "$*"; }
[ "$(uname -s)" = Linux ] || { echo "Needs Linux or WSL." >&2; exit 1; }
for c in curl ssh ssh-keygen python3 pkill; do
  command -v "$c" >/dev/null || { echo "Missing '$c'. On Ubuntu: sudo apt install curl openssh-client python3 procps" >&2; exit 1; }
done

say "Colab CLI (Google's official tool)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install -q --force "$CLI"
if "$(uv tool dir)/google-colab-cli/bin/python" -c 'import keyring,sys; sys.exit(keyring.get_keyring().priority > 0)'; then
  # Without a keyring (WSL, servers) the CLI asks for a Google login on every command.
  echo "No desktop keyring here: your Colab login will be kept in ~/.local/share/python_keyring (readable only by you)."
  uv tool install -q --force "$CLI" --with keyrings.alt
fi
colab version

say "SSH key for the private tunnel"
if [ -f ~/.ssh/id_ed25519 ] || [ -f ~/.ssh/id_ecdsa ]; then echo "Using your existing key."
else mkdir -p -m 700 ~/.ssh && ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519 && echo "Created ~/.ssh/id_ed25519"; fi

say "colab-llm"
mkdir -p "$APP" "$BIN"
SRC=$(dirname "${BASH_SOURCE[0]:-}")
for f in colab-llm serve.py bench.py gpu.py; do
  if [ -f "$SRC/serve.py" ] && [ -f "$SRC/install.sh" ]; then cp "$SRC/$f" "$APP/$f"
  else curl -fsSL "$RAW/$f" -o "$APP/$f"; fi
done
chmod +x "$APP/colab-llm"
ln -sf "$APP/colab-llm" "$BIN/colab-llm"
echo "Installed $BIN/colab-llm"

say "Pi coding agent"
if pi --version >/dev/null 2>&1; then echo "Already installed."
else
  # Piping the output keeps Pi's installer from opening Pi here; it can still ask to install Node.js.
  curl -fsSL https://pi.dev/install.sh | sh | cat || echo "Pi did not install. The API still works; see https://pi.dev"
fi

say "Done. If 'colab-llm' or 'pi' is not found later, open a new terminal."
if ( : </dev/tty ) 2>/dev/null; then exec "$BIN/colab-llm" </dev/tty; fi
echo "Run: colab-llm"
