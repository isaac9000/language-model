"""Run the whole pipeline on Modal: data download, BPE training, tokenization, LM training, sampling.

Everything lives on the `data` Volume:
    /vol/raw/          downloaded text corpora
    /vol/tokenizers/   <name>/vocab.json, merges.txt
    /vol/tokens/       <name>-train.bin, <name>-valid.bin (uint16)
    /vol/runs/         <run>/ckpt.pt, log.jsonl

Usage (dataset is "owt" or "tinystories"):
    uv run modal run modal_app.py::test                      # full pytest suite on Linux (incl. memory tests)
    uv run modal run modal_app.py::gpu_check                 # FlashAttention tests + benchmark on a B200
    uv run modal run --detach modal_app.py::prepare --dataset owt
    uv run modal run --detach modal_app.py::sweep --sweep-name owt-sweep --dataset owt --lrs 1e-3,2e-3,4e-3,8e-3 --train-args "--max-iters 2500"
    uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-base --train-args "--lr 2e-3"
    uv run modal run modal_app.py::sample --run-name owt-base --prompt "The"
    uv run modal run modal_app.py::spend                     # live estimate + Modal's actual billing
    uv run modal volume get data runs/owt-base/ckpt.pt artifacts/checkpoints/owt-base.pt
--train-args is passed straight to cs336_basics.train (see `python -m cs336_basics.train -h`).

Spend failsafe: every job records its own cost (runtime x the resources it reserves x Modal's
rates) in the `test-spend` Dict every 30s. Once the total across all jobs reaches BUDGET_USD,
running jobs commit the Volume and exit, and new jobs refuse to start.
"""

import json
import os
import shlex
import subprocess
import threading
import time

import modal

VOL = "/vol"
APP_NAME = "test"
volume = modal.Volume.from_name("data", create_if_missing=True)
app = modal.App(APP_NAME)

# ---------------------------------------------------------------------------
# Spend failsafe
# ---------------------------------------------------------------------------

BUDGET_USD = 100.0
# From `modal billing rates` on 2026-12-19.
RATES_PER_HOUR = {"cpu_core": 0.0473, "memory_gib": 0.008, "B200": 7.49, "L4": 0.74}
# Billed time the in-job clock can't see: container startup before the function body
# runs, and the idle window before the container shuts down afterwards.
OVERHEAD_MINUTES = 3.0
ledger = modal.Dict.from_name(f"{APP_NAME}-spend", create_if_missing=True)


def _resources(cpu: float, memory_mib: int, gpu: str | None = None) -> dict:
    # Request == limit: Modal bills max(request, usage), so pinning usage at the
    # request makes the cost estimate an upper bound rather than a guess.
    res = {"cpu": (cpu, cpu), "memory": (memory_mib, memory_mib)}
    if gpu:
        res["gpu"] = gpu
    return res


def _hourly_cost(res: dict) -> float:
    return (
        res["cpu"][0] * RATES_PER_HOUR["cpu_core"]
        + res["memory"][0] / 1024 * RATES_PER_HOUR["memory_gib"]
        + RATES_PER_HOUR.get(res.get("gpu"), 0.0)
    )


def _total_spend() -> float:
    return sum(ledger.values())


class _SpendGuard:
    """Context manager each job runs inside: refuses to start over budget, and
    hard-stops the job once total spend across all jobs reaches BUDGET_USD."""

    def __init__(self, job: str, res: dict, check_every: float = 30.0):
        self.rate = _hourly_cost(res)
        self.check_every = check_every
        self.key = f"{job}:{modal.current_function_call_id()}:{int(time.time())}"
        self.stop = threading.Event()

    def _record(self) -> float:
        hours = (time.time() - self.start) / 3600 + OVERHEAD_MINUTES / 60
        ledger[self.key] = hours * self.rate
        return _total_spend()

    def _watch(self) -> None:
        while not self.stop.wait(self.check_every):
            total = self._record()
            if total >= BUDGET_USD:
                print(f"SPEND FAILSAFE: estimated total ${total:.2f} >= ${BUDGET_USD:.0f} budget, stopping job", flush=True)
                try:
                    volume.commit()  # keep whatever checkpoints exist
                finally:
                    os._exit(3)

    def __enter__(self):
        spent = _total_spend()
        if spent >= BUDGET_USD:
            raise RuntimeError(f"spend failsafe: ${spent:.2f} already spent of ${BUDGET_USD:.0f} budget; not starting")
        print(f"[spend] ${spent:.2f} spent so far; this job costs ~${self.rate:.2f}/hour", flush=True)
        self.start = time.time()
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        print(f"[spend] job done; estimated total now ${self._record():.2f}", flush=True)


# ---------------------------------------------------------------------------
# Image, datasets, helpers
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget")
    .uv_pip_install(
        "torch~=2.11.0",
        "numpy>=2.4",
        "einops>=0.8",
        "einx>=0.4",
        "jaxtyping>=0.3",
        "regex>=2026.3.32",
        "wandb>=0.25",
        "tqdm>=4.67",
        "psutil>=7",
        "pytest>=9.0",
        "pytest-timeout",
        "tiktoken>=0.12.0",
    )
    .add_local_python_source("cs336_basics")
)
test_image = image.add_local_dir("tests", "/root/tests")

DATASETS = {
    "tinystories": {
        "train_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "valid_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        "vocab_size": 10000,
    },
    "owt": {
        "train_url": "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz",
        "valid_url": "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz",
        "vocab_size": 32000,
    },
}

TEST_RES = _resources(cpu=4, memory_mib=8192)
# 32 cores for parallel pre-tokenization / encoding; generous memory for the OWT pair index.
PREPARE_RES = _resources(cpu=32, memory_mib=131072)
TRAIN_RES = _resources(cpu=8, memory_mib=65536, gpu="B200")
SAMPLE_RES = _resources(cpu=2, memory_mib=16384, gpu="L4")


def _raw_path(dataset: str, split: str) -> str:
    return f"{VOL}/raw/{dataset}-{split}.txt"


def _tokenizer_dir(dataset: str) -> str:
    return f"{VOL}/tokenizers/{dataset}-{DATASETS[dataset]['vocab_size'] // 1000}k"


def _tokens_path(dataset: str, split: str) -> str:
    return f"{VOL}/tokens/{dataset}-{split}.bin"


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


# ---------------------------------------------------------------------------
# Remote jobs
# ---------------------------------------------------------------------------


@app.function(image=test_image, timeout=1800, **TEST_RES)
def run_tests() -> None:
    with _SpendGuard("test", TEST_RES):
        # Linux, so the rlimit-based encode_iterable memory test runs instead of being skipped.
        _sh("cd /root && python -m pytest -q -p no:cacheprovider tests")


@app.function(image=test_image, timeout=1800, **TRAIN_RES)
def gpu_check_remote() -> None:
    with _SpendGuard("gpu-check", TRAIN_RES):
        _sh("cd /root && python -m pytest -q -p no:cacheprovider tests/test_flash_attention.py")
        _sh("python -m cs336_basics.benchmark_attention")


@app.function(image=image, volumes={VOL: volume}, timeout=6 * 3600, **PREPARE_RES)
def prepare_remote(dataset: str) -> None:
    """Download -> train BPE -> tokenize train/valid. Each step skips work already on the Volume."""
    with _SpendGuard(f"prepare-{dataset}", PREPARE_RES):
        cfg = DATASETS[dataset]
        os.makedirs(f"{VOL}/raw", exist_ok=True)
        os.makedirs(f"{VOL}/tokens", exist_ok=True)

        for split in ("train", "valid"):
            dest = _raw_path(dataset, split)
            if os.path.exists(dest):
                print(f"{dest} already present")
                continue
            url = cfg[f"{split}_url"]
            if url.endswith(".gz"):
                _sh(f"wget -q -O - {shlex.quote(url)} | gunzip > {dest}.tmp")
            else:
                _sh(f"wget -q -O {dest}.tmp {shlex.quote(url)}")
            os.replace(f"{dest}.tmp", dest)
            volume.commit()
        _sh(f"ls -la {VOL}/raw")

        tok_dir = _tokenizer_dir(dataset)
        if os.path.exists(f"{tok_dir}/merges.txt"):
            print(f"{tok_dir} already present")
        else:
            _sh(
                f"python -m cs336_basics.pretokenization_example --input {_raw_path(dataset, 'train')} "
                f"--vocab-size {cfg['vocab_size']} --out-dir {tok_dir}"
            )
            volume.commit()

        for split in ("valid", "train"):
            dest = _tokens_path(dataset, split)
            if os.path.exists(dest):
                print(f"{dest} already present")
                continue
            # Encode onto local disk, then copy: many small appends to the Volume are slow.
            local = f"/tmp/{dataset}-{split}.bin"
            _sh(
                f"python -m cs336_basics.tokenize_data --tokenizer-dir {tok_dir} "
                f"--input {_raw_path(dataset, split)} --output {local}"
            )
            _sh(f"cp {local} {dest}.tmp")
            os.replace(f"{dest}.tmp", dest)
            volume.commit()


def _commit_periodically(stop: threading.Event, every_seconds: int = 300) -> None:
    # Persist checkpoints mid-run, so a preempted or crashed run can --resume.
    while not stop.wait(every_seconds):
        volume.commit()


@app.function(image=image, volumes={VOL: volume}, timeout=4 * 3600, **TRAIN_RES)
def train_remote(dataset: str, run_name: str, extra_args: list[str]) -> dict:
    from cs336_basics import train

    with _SpendGuard(f"train-{run_name}", TRAIN_RES):
        # Random-access batch reads from a network Volume are slow; train from local disk.
        local = {}
        for split in ("train", "valid"):
            local[split] = f"/tmp/{dataset}-{split}.bin"
            _sh(f"cp {_tokens_path(dataset, split)} {local[split]}")

        argv = [
            "--train-data", local["train"],
            "--val-data", local["valid"],
            "--vocab-size", str(DATASETS[dataset]["vocab_size"]),
            "--tokenizer-dir", _tokenizer_dir(dataset),
            "--out-dir", f"{VOL}/runs/{run_name}",
            "--run-name", run_name,
            "--resume",
            *extra_args,
        ]
        print("train args:", shlex.join(argv), flush=True)
        stop = threading.Event()
        threading.Thread(target=_commit_periodically, args=(stop,), daemon=True).start()
        try:
            return train.main(argv)
        finally:
            stop.set()
            volume.commit()


@app.function(image=image, volumes={VOL: volume}, timeout=1800, **SAMPLE_RES)
def sample_remote(run_name: str, prompt: str, num_samples: int, max_new_tokens: int, temperature: float, top_p: float):
    with _SpendGuard(f"sample-{run_name}", SAMPLE_RES):
        _sh(
            f"python -m cs336_basics.generate --checkpoint {VOL}/runs/{run_name}/ckpt.pt "
            f"--prompt {shlex.quote(prompt)} --num-samples {num_samples} --max-new-tokens {max_new_tokens} "
            f"--temperature {temperature} --top-p {top_p} --seed 0"
        )


# ---------------------------------------------------------------------------
# Local entrypoints
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def test() -> None:
    run_tests.remote()


@app.local_entrypoint()
def gpu_check() -> None:
    gpu_check_remote.remote()


@app.local_entrypoint()
def prepare(dataset: str = "owt") -> None:
    prepare_remote.remote(dataset)


@app.local_entrypoint()
def train(dataset: str = "owt", run_name: str = "owt-base", train_args: str = "") -> None:
    print(train_remote.remote(dataset, run_name, shlex.split(train_args)))


@app.local_entrypoint()
def sweep(
    sweep_name: str, dataset: str = "owt", lrs: str = "1e-3,2e-3,4e-3,8e-3", train_args: str = "--max-iters 2500"
) -> None:
    """One run per peak LR, named <sweep-name>-lr<lr>, all in parallel on separate B200s (same cost as in sequence).

    Use a new --sweep-name for each new config: runs resume from an existing checkpoint of the same name,
    and fail if its config differs.
    """
    calls = {}
    for lr in lrs.split(","):
        run_name = f"{sweep_name}-lr{lr}"
        calls[lr] = train_remote.spawn(dataset, run_name, shlex.split(train_args) + ["--lr", lr])
    for lr, call in calls.items():
        try:
            print(f"lr {lr}: {call.get()}")
        except Exception as e:  # a diverged run raises; report it and keep collecting the others
            print(f"lr {lr}: failed ({e})")


@app.local_entrypoint()
def sample(
    run_name: str = "owt-base",
    prompt: str = "The",
    num_samples: int = 3,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> None:
    sample_remote.remote(run_name, prompt, num_samples, max_new_tokens, temperature, top_p)


@app.local_entrypoint()
def spend(since: str = "2026-12-19") -> None:
    """Failsafe ledger (live) next to Modal's actual billing for this app (can lag ~1 hour)."""
    entries = dict(ledger.items())
    for key, cost in sorted(entries.items()):
        print(f"  {key:60s} ${cost:7.2f}")
    print(f"estimated total (failsafe ledger): ${sum(entries.values()):.2f} of ${BUDGET_USD:.0f} budget")
    # Hourly: Modal reports only complete intervals (in UTC), so a daily report omits the current UTC day.
    report = subprocess.run(
        ["modal", "billing", "report", "--start", since, "-r", "h", "--json"], capture_output=True, text=True, check=True
    )
    billed = sum(float(row["cost"]) for row in json.loads(report.stdout) if row["description"] == APP_NAME)
    print(f"actual Modal billing for app '{APP_NAME}' since {since}: ${billed:.2f}")
