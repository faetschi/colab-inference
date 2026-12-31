"""Ask Colab for one GPU through its official API. `colab-llm` runs this with the Colab CLI's own Python.

`colab new` uses an older route that Google cuts off after 30 seconds with a bare "503". The official API keeps
the request running and says why it failed. It needs a Google Cloud project with colaboratory.googleapis.com
enabled (no billing needed). It gets one request: repeated ones are what users say got their accounts blocked.

Uses the sign-in and session list of google-colab-cli, which is why install.sh pins its version.
"""
import sys, time, uuid

API = "https://colaboratory.googleapis.com/v1beta"
WAIT = 300  # seconds


def create(http, project, gpu, runtime, clock=time.monotonic):
    """Return the new machine's URL. Exits with Google's reason if there is none."""
    head = {"x-goog-user-project": project}

    def ask(method, path, **kw):
        reply = http.request(method, f"{API}/{path}", headers=head, timeout=90, **kw)
        try:
            body = reply.json()
        except ValueError:
            body = {}
        if reply.status_code == 200:
            return body
        why = body.get("error", {}).get("message") or f"HTTP {reply.status_code}"
        if reply.status_code == 403:
            why += (f"\nCheck that the project '{project}' belongs to the account you signed in with and that the "
                    f"Colaboratory API is enabled:\n  https://console.cloud.google.com/apis/library/"
                    f"colaboratory.googleapis.com?project={project}")
        sys.exit(f"Google refused: {why}")

    spec = {"variant": "VARIANT_GPU", "accelerator": gpu, "shape": "SHAPE_STANDARD"}
    op = ask("POST", "runtimes", params={"runtimeId": runtime}, json={"runtimeSpec": spec})
    end = clock() + WAIT
    while not op.get("done"):
        if clock() > end:
            sys.exit(f"Google did not answer within {WAIT // 60} minutes.")
        op = ask("GET", f"{op['name']}:wait", params={"timeout": "30s"})
    if "error" in op:
        if "NO_RUNTIMES" in str(op["error"]):
            sys.exit(f"Google has no free {gpu} right now (NO_RUNTIMES). Your request was fine.")
        sys.exit(f"Google could not start the machine: {op['error'].get('message')}")
    return op["response"]["connectionInfo"]["url"]


def main(name, gpu, project):
    from colab_cli.common import state
    from colab_cli.state import SessionState

    running = [m.endpoint for m in state.client.list_assignments() if m.accelerator.value == gpu]
    if running:
        sys.exit(f"A {gpu} is already running on this account and using units: {', '.join(running)}\n"
                 "Release it with 'colab stop -s NAME' (the name above) or in the browser, then try again.")
    runtime = f"colab-llm-{uuid.uuid4().hex[:8]}"
    http = state.client.session
    try:
        url = create(http, project, gpu, runtime)
        # The CLI's other commands know the machine by the id that is part of its address.
        machine = next((m for m in state.client.list_assignments() if m.endpoint in url), None)
        if machine is None:
            sys.exit("The machine started but the Colab CLI cannot see it, so it was released.")
        proxy = machine.runtime_proxy_info
        state.store.add(SessionState(name=name, token=proxy.token, url=proxy.url, endpoint=machine.endpoint,
                                     token_expires_at=proxy.expires_at(), variant="GPU", accelerator=gpu))
    except BaseException:
        # Never leave a paid machine behind, also on Ctrl-C. Deleting one that was never made does nothing.
        http.delete(f"{API}/runtimes/{runtime}", headers={"x-goog-user-project": project}, timeout=60)
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
