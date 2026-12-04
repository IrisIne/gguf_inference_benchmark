"""Measure local llama-server inference under controlled prompt and load changes."""

import argparse
import csv
import hashlib
import json
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


CONTEXT_SIZE = 12288
THREADS = 8
SEED = 42

SCENARIOS = (
    ("base", "short", 128, 1),
    ("long_input", "long", 128, 1),
    ("long_output", "short", 512, 1),
    ("parallel_2", "short", 128, 2),
    ("parallel_3", "short", 128, 3),
)

REQUEST_FIELDS = (
    "row", "quant", "model_file", "gpu_layers", "scenario", "repeat",
    "request_index", "concurrency", "prompt_type", "prompt_tokens",
    "target_output_tokens", "output_tokens", "prompt_processed_tokens",
    "cache_tokens", "ttft_ms", "mean_output_token_ms", "latency_ms",
    "output_tokens_per_s", "rss_mib", "stop_type",
)

BATCH_FIELDS = (
    "row", "scenario", "repeat", "concurrency", "output_tokens",
    "wall_ms", "aggregate_tokens_per_s", "rss_mib",
)

METRICS = (
    "ttft_ms", "mean_output_token_ms", "latency_ms",
    "output_tokens_per_s", "rss_mib", "cache_tokens",
    "prompt_processed_tokens",
)


def build_prompts():
    categories = ("grocery", "electronics", "clothing", "transport")
    regions = ("north", "south", "east", "west")
    header = "Analyze the following transaction log. Identify unusual patterns.\n"
    footer = "Write a concise audit note with numbered observations.\nAnswer:\n"
    lines = [
        f"Transaction {index:03d}: amount={25 + (index * 37) % 900}.40; "
        f"category={categories[index % 4]}; region={regions[(index // 3) % 4]}; "
        f"status=approved.\n"
        for index in range(1, 121)
    ]
    return {
        "short": header + "".join(lines[:3]) + footer,
        "long": header + "".join(lines) + footer,
    }


def post_json(url, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=timeout)


def tokenize(base_url, prompt):
    with post_json(f"{base_url}/tokenize", {"content": prompt}) as response:
        return len(json.load(response)["tokens"])


def available_port():
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


def wait_for_server(process, base_url, log_path):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited; see {log_path}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become ready; see {log_path}")


def start_server(server, model, gpu_layers, concurrency, log_path):
    port = available_port()
    base_url = f"http://127.0.0.1:{port}"
    command = [
        str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", str(gpu_layers), "-np", str(concurrency), "-c", str(CONTEXT_SIZE),
        "-t", str(THREADS), "-tb", str(THREADS), "-fa", "auto", "--cache-prompt",
    ]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_for_server(process, base_url, log_path)
    except Exception:
        stop_server(process)
        raise
    return process, base_url


def stop_server(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def rss_mib(pid):
    output = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(pid)], text=True
    ).strip()
    return int(output) / 1024 if output else 0.0


def monitor_rss(pid, stop, samples):
    while not stop.is_set():
        try:
            samples.append(rss_mib(pid))
        except (subprocess.CalledProcessError, ValueError):
            break
        stop.wait(0.2)


def complete(base_url, prompt, output_tokens, gate):
    gate.wait()
    started = time.perf_counter_ns()
    payload = {
        "prompt": prompt,
        "n_predict": output_tokens,
        "temperature": 0,
        "seed": SEED,
        "stream": True,
        "cache_prompt": True,
        "ignore_eos": True,
    }
    first_token = None
    final = None
    ended = None
    with post_json(f"{base_url}/completion", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("stop"):
                final = event
                ended = time.perf_counter_ns()
                break
            if first_token is None and (event.get("tokens") or event.get("content")):
                first_token = time.perf_counter_ns()
    if first_token is None or final is None or ended is None:
        raise RuntimeError("Incomplete streaming response")
    timings = final["timings"]
    generated = int(timings["predicted_n"])
    if generated != output_tokens:
        raise RuntimeError(f"Expected {output_tokens} tokens, got {generated}")
    return {
        "started_ns": started,
        "ended_ns": ended,
        "output_tokens": generated,
        "prompt_processed_tokens": int(timings["prompt_n"]),
        "cache_tokens": int(timings["cache_n"]),
        "ttft_ms": (first_token - started) / 1e6,
        "mean_output_token_ms": float(timings["predicted_per_token_ms"]),
        "latency_ms": (ended - started) / 1e6,
        "output_tokens_per_s": float(timings["predicted_per_second"]),
        "stop_type": final["stop_type"],
    }


def run_batch(process, base_url, prompt, output_tokens, concurrency):
    stop = threading.Event()
    samples = []
    monitor = threading.Thread(
        target=monitor_rss, args=(process.pid, stop, samples), daemon=True
    )
    monitor.start()
    gate = threading.Event()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(complete, base_url, prompt, output_tokens, gate)
                for _ in range(concurrency)
            ]
            gate.set()
            requests = [future.result() for future in futures]
    finally:
        stop.set()
        monitor.join()
    peak_rss = max(samples, default=rss_mib(process.pid))
    wall_ms = (
        max(request["ended_ns"] for request in requests)
        - min(request["started_ns"] for request in requests)
    ) / 1e6
    return requests, peak_rss, wall_ms


def percentile(values, percentage):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(requests, batches, metadata):
    summary = []
    groups = sorted({(row["row"], row["scenario"]) for row in requests})
    for row_name, scenario in groups:
        rows = [
            row for row in requests
            if row["row"] == row_name and row["scenario"] == scenario
        ]
        phases = [("all", rows)]
        if scenario == "long_input":
            phases.extend((
                ("first", [row for row in rows if row["repeat"] == 1]),
                ("repeats_2_3", [row for row in rows if row["repeat"] in (2, 3)]),
            ))
        matching_batches = [
            batch for batch in batches
            if batch["row"] == row_name and batch["scenario"] == scenario
        ]
        for phase, selected in phases:
            current_batches = matching_batches
            if phase == "first":
                current_batches = [batch for batch in matching_batches if batch["repeat"] == 1]
            elif phase == "repeats_2_3":
                current_batches = [batch for batch in matching_batches if batch["repeat"] in (2, 3)]
            example = selected[0]
            result = {
                "model": metadata["model"],
                "model_sha256": metadata["models"][example["quant"]]["sha256"],
                "engine": metadata["engine"].splitlines()[0],
                "hardware": metadata["hardware"]["Chip"],
                "memory": metadata["hardware"]["Memory"],
                "context_size": metadata["context_size"],
                "threads": metadata["threads"],
                "flash_attention": metadata["flash_attention"],
                "temperature": metadata["temperature"],
                "seed": metadata["seed"],
                "cache_prompt": metadata["cache_prompt"],
                "ignore_eos": metadata["ignore_eos"],
                "row": row_name,
                "quant": example["quant"],
                "model_file": example["model_file"],
                "gpu_layers": example["gpu_layers"],
                "scenario": scenario,
                "phase": phase,
                "n_requests": len(selected),
                "n_batches": len(current_batches),
                "concurrency": example["concurrency"],
                "prompt_type": example["prompt_type"],
                "prompt_tokens": example["prompt_tokens"],
                "target_output_tokens": example["target_output_tokens"],
                "output_tokens_median": statistics.median(row["output_tokens"] for row in selected),
            }
            for metric in METRICS:
                values = [row[metric] for row in selected]
                result[f"{metric}_mean"] = round(statistics.mean(values), 3)
                result[f"{metric}_median"] = round(statistics.median(values), 3)
            throughputs = [batch["aggregate_tokens_per_s"] for batch in current_batches]
            result["aggregate_tokens_per_s_mean"] = round(statistics.mean(throughputs), 3)
            result["aggregate_tokens_per_s_median"] = round(statistics.median(throughputs), 3)
            if example["concurrency"] > 1:
                latencies = [row["latency_ms"] for row in selected]
                result["latency_p50_ms"] = round(percentile(latencies, 50), 3)
                result["latency_p95_ms"] = round(percentile(latencies, 95), 3)
            else:
                result["latency_p50_ms"] = ""
                result["latency_p95_ms"] = ""
            summary.append(result)
    return summary


def write_csv(path, rows, fields):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hardware_name():
    result = subprocess.run(
        ["system_profiler", "SPHardwareDataType"], capture_output=True, text=True
    )
    return {
        key.strip(): value.strip()
        for line in result.stdout.splitlines()
        if ":" in line
        for key, value in [line.split(":", 1)]
        if key.strip() in ("Chip", "Memory")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=Path("llama-server"))
    parser.add_argument("--model-q4", type=Path, default=Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    parser.add_argument("--model-q8", type=Path, default=Path("models/qwen2.5-1.5b-instruct-q8_0.gguf"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three repeats are required")
    for model in (args.model_q4, args.model_q8):
        if not model.is_file():
            parser.error(f"Model file is missing: {model}")

    args.output.mkdir(parents=True, exist_ok=True)
    log_dir = args.output / "logs"
    log_dir.mkdir(exist_ok=True)
    prompts = build_prompts()
    rows = (
        ("q4_cpu", "Q4_K_M", args.model_q4, "0"),
        ("q4_metal", "Q4_K_M", args.model_q4, "all"),
        ("q8_metal", "Q8_0", args.model_q8, "all"),
    )
    metadata = {
        "engine": subprocess.check_output(
            [str(args.server), "--version"], stderr=subprocess.STDOUT, text=True
        ).splitlines()[0],
        "hardware": hardware_name(),
        "model": "Qwen2.5-1.5B-Instruct-GGUF",
        "model_source": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9",
        "models": {
            quant: {"file": str(model), "sha256": sha256(model), "bytes": model.stat().st_size}
            for quant, model in (("Q4_K_M", args.model_q4), ("Q8_0", args.model_q8))
        },
        "temperature": 0,
        "seed": SEED,
        "repeats": args.repeats,
        "context_size": CONTEXT_SIZE,
        "threads": THREADS,
        "flash_attention": "auto",
        "cache_prompt": True,
        "ignore_eos": True,
        "prompts": {
            name: {"sha256": hashlib.sha256(prompt.encode()).hexdigest(), "characters": len(prompt)}
            for name, prompt in prompts.items()
        },
    }
    requests = []
    batches = []
    for row_name, quant, model, gpu_layers in rows:
        for scenario, prompt_type, output_tokens, concurrency in SCENARIOS:
            log_path = log_dir / f"{row_name}_{scenario}.log"
            process, base_url = start_server(
                args.server, model, gpu_layers, concurrency, log_path
            )
            print(f"{row_name} / {scenario}", flush=True)
            try:
                prompt = prompts[prompt_type]
                prompt_tokens = tokenize(base_url, prompt)
                expected = (80, 160) if prompt_type == "short" else (2000, 4000)
                if not expected[0] <= prompt_tokens <= expected[1]:
                    raise ValueError(f"Unexpected {prompt_type} prompt length: {prompt_tokens}")
                for repeat in range(1, args.repeats + 1):
                    measured, peak_rss, wall_ms = run_batch(
                        process, base_url, prompt, output_tokens, concurrency
                    )
                    total_tokens = sum(item["output_tokens"] for item in measured)
                    batches.append({
                        "row": row_name,
                        "scenario": scenario,
                        "repeat": repeat,
                        "concurrency": concurrency,
                        "output_tokens": total_tokens,
                        "wall_ms": round(wall_ms, 3),
                        "aggregate_tokens_per_s": round(total_tokens * 1000 / wall_ms, 3),
                        "rss_mib": round(peak_rss, 3),
                    })
                    for request_index, item in enumerate(measured, start=1):
                        requests.append({
                            "row": row_name,
                            "quant": quant,
                            "model_file": model.name,
                            "gpu_layers": gpu_layers,
                            "scenario": scenario,
                            "repeat": repeat,
                            "request_index": request_index,
                            "concurrency": concurrency,
                            "prompt_type": prompt_type,
                            "prompt_tokens": prompt_tokens,
                            "target_output_tokens": output_tokens,
                            "output_tokens": item["output_tokens"],
                            "prompt_processed_tokens": item["prompt_processed_tokens"],
                            "cache_tokens": item["cache_tokens"],
                            "ttft_ms": round(item["ttft_ms"], 3),
                            "mean_output_token_ms": round(item["mean_output_token_ms"], 3),
                            "latency_ms": round(item["latency_ms"], 3),
                            "output_tokens_per_s": round(item["output_tokens_per_s"], 3),
                            "rss_mib": round(peak_rss, 3),
                            "stop_type": item["stop_type"],
                        })
                    print(
                        f"  repeat {repeat}: {wall_ms / 1000:.2f} s, "
                        f"{total_tokens * 1000 / wall_ms:.1f} tok/s", flush=True
                    )
                write_csv(args.output / "requests.csv", requests, REQUEST_FIELDS)
                write_csv(args.output / "batches.csv", batches, BATCH_FIELDS)
                summary = summarize(requests, batches, metadata)
                write_csv(args.output / "summary.csv", summary, tuple(summary[0]))
                (args.output / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
                )
            finally:
                stop_server(process)
    print(f"Saved results in {args.output}")


if __name__ == "__main__":
    main()
