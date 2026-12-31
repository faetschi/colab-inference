"""Offline checks with a fake `colab` command. Run: python3 test_colab_llm.py"""
import ast, contextlib, io, json, os, re, subprocess, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import gpu

CLI = Path(__file__).resolve().parent / "colab-llm"
FAKE = """#!/bin/bash
echo "$*" >> "$HOME/calls"
case "$1" in
  status) exit 1 ;;
  exec) echo "Tesla T4" ;;
esac
"""


class Api(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "qwen", "max_model_len": 200000}]}).encode())

    def do_POST(self):
        """Counts words as tokens and answers with every 8-digit code it was sent."""
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][0]["content"]
        n = len(text.split())
        self.send_response(200)
        self.end_headers()
        answer = "codes " + " ".join(re.findall(r"code is (\d{8})", text))
        for event in ({"choices": [{"delta": {"content": answer}}]},
                      {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 5,
                                                "prompt_tokens_details": {"cached_tokens": n * 9 // 10}}}):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


class Test(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        gpu = '#!/bin/bash\necho "gpu $*" >> "$HOME/calls"; exit "${NEW_RC:-0}"\n'
        for name, body in (("colab", FAKE), ("python", gpu), ("pi", '#!/bin/bash\necho "pi $*"\n')):
            (self.home / name).write_text(body)
            (self.home / name).chmod(0o755)

    def run_cli(self, *args, **env):
        env = {**os.environ, "HOME": str(self.home), "PATH": f"{self.home}:{os.environ['PATH']}", "PORT": "1", "COLAB_PROJECT": "test-project", **env}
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
        self.assertIn("Try again in a few hours", r.stderr)
        self.assertIn("G4 test-project", self.calls())
        self.assertEqual(self.calls().count("gpu "), 1)
        self.assertNotIn("exec", self.calls())

    def test_unknown_model_asks_for_nothing(self):
        self.assertNotEqual(self.run_cli("start", "gpt").returncode, 0)
        self.assertFalse((self.home / "calls").exists())

    def test_gpu_request_and_its_errors(self):
        done = {"done": True, "response": {"connectionInfo": {"url": "https://8080-gpu-x.dev"}}}
        sold_out = {"done": True, "error": {"message": "x", "details": [{"reason": "NO_RUNTIMES"}]}}

        def run(*replies):
            sent = []

            class Http:
                def request(self, method, url, headers, **kw):
                    sent.append(method)
                    status, body = replies[min(len(sent), len(replies)) - 1]
                    return SimpleNamespace(status_code=status, json=lambda: body)

            clock = iter(range(0, 10000, 100)).__next__
            try:
                return gpu.create(Http(), "my-project", "G4", "r1", clock), sent
            except SystemExit as e:
                return str(e), sent

        pending = (200, {"name": "operations/1"})
        self.assertEqual(run(pending, (200, done)), ("https://8080-gpu-x.dev", ["POST", "GET"]))
        self.assertIn("NO_RUNTIMES", run(pending, (200, sold_out))[0])
        self.assertIn("apis/library", run((403, {"error": {"message": "disabled"}}))[0])
        message, sent = run(pending)  # never finishes
        self.assertIn("did not answer", message)
        self.assertEqual(sent.count("POST"), 1)

    def test_silent_new_machine_is_kept(self):
        (self.home / "colab").write_text(FAKE.replace('echo "Tesla T4"', "exit 1"))
        r = self.run_cli("start", "qwen")
        self.assertIn("still yours", r.stderr)
        self.assertNotIn("stop -s", self.calls())

    def test_other_gpu(self):
        r = self.run_cli("start", "deepseek", "--gpu", "L4")
        self.assertIn("needs the G4", r.stderr)
        self.assertFalse((self.home / "calls").exists())
        r = self.run_cli("start", "qwen", "--gpu", "a100")  # the fake machine says it is a T4
        self.assertIn("did not give you a A100", r.stderr)
        self.assertIn("A100 test-project", self.calls())

    def test_missing_project_asks_for_nothing(self):
        r = self.run_cli("start", "qwen", COLAB_PROJECT="")
        self.assertIn("colab-llm project", r.stderr)
        self.assertNotIn("gpu ", self.calls())

    def test_project_is_saved_and_checked(self):
        self.assertIn("not a project ID", self.run_cli("project", "My Project").stderr)
        self.run_cli("project", "my-project-1", COLAB_PROJECT="")
        self.assertIn("my-project-1", self.run_cli("project", COLAB_PROJECT="").stdout)

    def test_bench_against_fake_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        (self.home / ".local/state/colab-llm").mkdir(parents=True)
        r = self.run_cli("bench", "--context", "4000", "--agents", "2", PORT=str(server.server_port))
        server.shutdown()
        self.assertIn("codes_found                4/4", r.stdout, r.stderr)
        self.assertIn("reused                     0.9", r.stdout)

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
        server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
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
        self.assertEqual(providers["colab"]["models"][0]["thinkingLevelMap"]["medium"], "high")
        path.write_text("{ // comment\n}")
        self.assertNotEqual(self.run_cli("pi", PORT=port).returncode, 0)
        self.assertEqual(path.read_text(), "{ // comment\n}")
        server.shutdown()


if __name__ == "__main__":
    unittest.main()
