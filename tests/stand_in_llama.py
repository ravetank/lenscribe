"""A stand-in for llama.cpp's llama-server program, for the tests of tools/compare_engines.py.

What it prints was copied from the source of release b12939, December 2026. The environment
variable STAND_IN_LLAMA changes how it behaves.
"""

import json
import os
import sys
import threading

CARDS = ("NVIDIA GeForce RTX 3090", "NVIDIA GeForce GTX 1070")


def main(words):
    how = json.loads(os.environ.get("STAND_IN_LLAMA", "{}"))
    called = how.get("called", "Vulkan")
    if words == ["--version"]:
        build = how.get("build", 12939)
        print(f"version: 1.2.3 (build {build}, commit abc1234)", file=sys.stderr)
        print("built with Clang 20.1.8 for Windows x86_64", file=sys.stderr)
        return
    if words == ["--list-devices"]:
        print("Available devices:")
        for number, card in enumerate(how.get("cards", CARDS)):
            print(f"  {called}{number}: {card} (24576 MiB, 23000 MiB free)")
        if not how.get("cards", CARDS):
            print("  (none)")
        return

    from stand_in_server import StandInServer

    given = dict(zip(words[::2], words[1::2], strict=True))
    device = given["--device"]
    if int(given["--log-verbosity"]) >= 4:
        layers = 33 if device != "none" else 0
        if device != "none":
            shown = how.get("runs_on", device)
            print(f"llama_prepare_model_devices: using device {shown} (x) (0000:01:00.0) - 1 MiB")
        print(f"load_tensors: offloaded {how.get('layers', layers)}/33 layers to GPU")
        vision = how.get("vision_on", device if device != "none" else "CPU")
        print(f"mtmd_backends: using {vision} backend")
    if how.get("fails"):
        print("out of memory", flush=True)
        sys.exit(3)
    server = StandInServer(port=int(given["--port"]))
    server.model_path = how.get("model_path", given["--model"])
    server.slots = int(given["--parallel"])
    server.seconds = how.get("seconds", 0)
    says = how.get("says", {})  # other names than the stand-in server's own

    def answer(body):
        name = json.loads(server.chat(body))["name"]
        return json.dumps({"name": says.get(name, name)})

    server.answer = answer
    print("ready", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main(sys.argv[1:])
