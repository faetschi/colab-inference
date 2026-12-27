"""Ask Colab for one GPU and wait for it. `colab-llm` runs this with the Colab CLI's own Python.

`colab new` gives up on a request when Google's web server cuts it off after 30 seconds, and then sends new ones.
Large GPUs can take longer than that. So this sends a single request and keeps looking for the machine it started.
Repeated requests are also what users say got their accounts blocked.

Uses internals of google-colab-cli, which is why install.sh pins its version.
"""
import sys, time, uuid

WAIT = 300  # seconds


def request(client, notebook, kind, known, clock=time.monotonic, sleep=time.sleep):
    """The new machine, or None if Google did not start one."""
    began = clock()
    try:
        return client._post_assignment(notebook, client._get_assignment(notebook, **kind).token, **kind)
    except Exception as e:
        reply = getattr(e, "response", None)
        status = getattr(reply, "status_code", None)
        if '"outcome":5' in getattr(reply, "text", "").replace(" ", ""):
            sys.exit("Google is refusing this account at the moment. Do not keep trying: wait a few hours, "
                     "then check that Colab works in the browser.")
        if status == 412:
            sys.exit("Google refused: too many machines are running, or a usage limit was reached. See 'colab sessions'.")
        # Anything else that has a status is a clear no. A cut-off or lost connection leaves the outcome open.
        if status not in (None, 502, 503, 504):
            raise
        print(f"No answer yet ({status or type(e).__name__}).", flush=True)
    # A quick error is a refusal; a cut-off request may still be starting the machine.
    end = clock() + (WAIT if clock() - began > 25 else 30)
    while clock() < end:
        sleep(15)
        try:
            found = client._get_assignment(notebook, **kind)
            if hasattr(found, "endpoint"):
                return found
            for machine in client.list_assignments():
                if machine.accelerator == kind["accelerator"] and machine.endpoint not in known:
                    return machine
        except Exception as e:
            print(f"Could not check ({type(e).__name__}), still waiting.", flush=True)
    return None


def main(name, gpu):
    from colab_cli.client import Accelerator, Shape, Variant
    from colab_cli.common import state
    from colab_cli.state import SessionState

    accelerator = Accelerator(gpu)
    known = {m.endpoint for m in state.client.list_assignments() if m.accelerator == accelerator}
    if known:
        sys.exit(f"A {gpu} is already running on this account and using units: {', '.join(known)}\n"
                 "Release it with 'colab stop -s NAME' (the name above) or in the browser, then try again.")
    kind = {"variant": Variant.GPU, "accelerator": accelerator, "shape": Shape.STANDARD}
    machine = request(state.client, uuid.uuid4(), kind, known)
    if machine is None:
        sys.exit(1)
    proxy = machine.runtime_proxy_info
    state.store.add(SessionState(name=name, token=proxy.token, url=proxy.url, endpoint=machine.endpoint,
                                 token_expires_at=proxy.expires_at(), variant="GPU", accelerator=gpu))


if __name__ == "__main__":
    main(*sys.argv[1:])
