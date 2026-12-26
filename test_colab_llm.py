"""Offline checks with a fake `colab` command. Run: python3 test_colab_llm.py"""
import ast, json, os, re, subprocess, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CLI = Path(__file__).resolve().parent / "colab-llm"
FAKE = """#!/bin/bash
echo "$*" >> "$HOME/calls"
case "$1" in
  status) exit 1 ;;
  new) exit "${NEW_RC:-0}" ;;
  exec) echo "Tesla T4" ;;
esac
"""


class Api(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "qwen", "max_model_len": 200000}]}).encode())

    def log_message(self, *a):
        pass


class Test(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        for name, body in (("colab", FAKE), ("pi", '#!/bin/bash\necho "pi $*"\n')):
            (self.home / name).write_text(body)
            (self.home / name).chmod(0o755)

    def run_cli(self, *args, **env):
        env = {**os.environ, "HOME": str(self.home), "PATH": f"{self.home}:{os.environ['PATH']}", "PORT": "1", **env}
        env.pop("PI_CODING_AGENT_DIR", None)
        return subprocess.run(["python3", str(CLI), *args], env=env, text=True, capture_output=True, timeout=60)

    def calls(self):
        return (self.home / "calls").read_text()

    def test_wrong_gpu_is_released(self):
        r = self.run_cli("start", "qwen")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Tesla T4", r.stderr)
        self.assertIn("stop -s colab-llm", self.calls())

    def test_no_gpu_available(self):
        r = self.run_cli("start", "qwen", NEW_RC="1")
        self.assertIn("No G4 right now", r.stderr)
        self.assertNotIn("exec", self.calls())

    def test_unknown_model_asks_for_nothing(self):
        self.assertNotEqual(self.run_cli("start", "gpt").returncode, 0)
        self.assertFalse((self.home / "calls").exists())

    def test_bad_idle_asks_for_nothing(self):
        self.assertIn("whole number", self.run_cli("start", "qwen", IDLE="30m").stderr)
        self.assertFalse((self.home / "calls").exists())

    def test_idle_detection(self):
        tree = ast.parse((CLI.parent / "serve.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", "") == "activity"]
        scope = {"re": re}
        exec(compile(tree, "serve.py", "exec"), scope)
        for tokens, running in (
            ("llamacpp:tokens_predicted_total", "llamacpp:requests_processing"),
            ('vllm:generation_tokens_total{engine="0",model_name="qwen"}', 'vllm:num_requests_running{engine="0"}'),
        ):
            used = lambda n, r, before: scope["activity"](f"# HELP x\n{tokens} {n}\n{running} {r}\n", before)[0]
            self.assertFalse(used(5, 0, ["5"]))
            self.assertTrue(used(6, 0, ["5"]))
            self.assertTrue(used(5, 1.0, ["5"]))
        self.assertTrue(scope["activity"]("renamed_metric 1\n", [])[0])

    def test_pi_config_is_merged_or_left_alone(self):
        server = HTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = str(server.server_port)
        path = self.home / ".pi/agent/models.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"providers": {"mine": {"baseUrl": "x"}}}')
        r = self.run_cli("pi", "-p", "hi", PORT=port)
        self.assertIn("pi --provider colab --model qwen -p hi", r.stdout)
        providers = json.loads(path.read_text())["providers"]
        self.assertEqual(providers["mine"], {"baseUrl": "x"})
        self.assertEqual(providers["colab"]["models"][0]["contextWindow"], 200000)
        path.write_text("{ // comment\n}")
        self.assertNotEqual(self.run_cli("pi", PORT=port).returncode, 0)
        self.assertEqual(path.read_text(), "{ // comment\n}")
        server.shutdown()


if __name__ == "__main__":
    unittest.main()
