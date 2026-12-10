import os
import ast
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

def uvicorn_health():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    args = ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]
    process = subprocess.Popen([sys.executable, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError(f"Uvicorn exited with status {process.returncode}")
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                    result = response.read().decode("utf-8")
                    assert response.status == 200 and result == '{"status":"ok"}'
                    return "$ python " + " ".join(args) + "\nGET /health HTTP 200 " + result
            except OSError:
                time.sleep(.5)
        raise RuntimeError("Uvicorn health check timed out")
    finally:
        process.terminate()
        process.wait(timeout=10)

def command(*args, expected=0):
    result = subprocess.run([sys.executable, "-X", "utf8", *args], text=True, encoding="utf-8",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "."})
    print(result.stdout, end="")
    if result.returncode != expected:
        raise RuntimeError(f"{args} returned {result.returncode}, expected {expected}")
    return "$ python " + " ".join(args) + "\n" + result.stdout + f"Exit status {result.returncode}\n"

def main():
    runs = [
        command("-m", "mlops.pipeline_gates"),
        command("-m", "mlops.pipeline_gates", "--simulate-failure", expected=1),
        command("tests/api_checks.py"),
        command("scripts/partE_responsible_ai.py"),
    ]
    if shutil.which("docker"):
        docker = "Docker is installed. Record the actual image build, run and health output here after testing the image."
    else:
        docker = "Docker was unavailable on this host. Image build could not be executed. The Dockerfile is included."
    docker += "\n\nLocal Uvicorn verification:\n\n```text\n" + uvicorn_health() + "\n```"
    sections = "\n\n".join("```text\n" + run + "```" for run in runs)
    metric_line = next(line for line in runs[2].splitlines() if line.startswith("Monitoring counters"))
    latency = ast.literal_eval(metric_line.partition(": ")[2])["latency_ms"]
    latency_table = "| Metric | Latency (ms) |\n| --- | ---: |\n" + "\n".join(
        f"| {key.upper()} | {value:.3f} |" for key, value in latency.items()
    )
    Path("docs/verification_log.md").write_text(
        "# Verification log\n\n" + sections + "\n\n## Interpretation\n\n"
        + latency_table + "\n\n"
        "P99 exposes slow tail requests that affect some customers even when average latency is low. "
        "The minority-share gate is configurable so a genuinely rare event can pass a prevalence floor set for its own baseline.\n\n"
        "## Packaging verification\n\n" + docker + "\n", encoding="utf-8"
    )

if __name__ == "__main__":
    main()
