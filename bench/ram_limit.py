#!/usr/bin/env python3
"""Measures how fast llama.cpp generates text with less RAM than the model needs.

    sudo ./ram_limit.py run --server LLAMA_SERVER --model FILE.gguf --out DIR [OPTIONS]
    ./ram_limit.py table DIR

`run` starts the server once for each limit and round, in a new cgroup with this memory limit and
without swap, and lets it generate the same text. The model is evicted from the page cache before
each run. Each round tests the limits in a different order, so a machine that gets faster or slower
over time affects all of them. `table` evaluates the runs in DIR. Another `run` with the same DIR
adds more rounds.

The weights are read from the mapped model file: --no-repack, and no GPU. With default options on
x86, llama.cpp repacks most 4-bit weights into anonymous memory. Without swap, the kernel can't
evict these copies, so the server either has enough RAM for them or doesn't run at all. One run in
each round uses the default options without a limit, to show how fast that is.

`run` needs root for the cgroup, for evicting the model, and for the read-ahead setting of the disk,
which is restored as soon as the model is loaded. The server runs as the user who ran sudo. Nothing
else should run on the machine at the same time."""
import argparse
import contextlib
import ctypes
import http.client
import json
import os
import platform
import pwd
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

MIB = 1 << 20
QUESTION = ("Tell me about a journey on foot from Lisbon to Tallinn: the towns on the way, the "
            "food, the weather, the people, and what each country is known for. Do not use lists.")
# The limits that are tested by default, in percent of the size of the model.
DEFAULT_LIMITS = (50, 60, 70, 80, 90, 100)
# After loading, the page cache contains the part of the model that was read last, not the part that
# is used, so the first tokens read more from disk than the later ones. A run is in a steady state
# once a window of this many tokens reads at most 1.25 times as much as the average of the windows
# after it. A smaller factor doesn't work, because the amount also depends on which experts the text
# needs.
WINDOW = 16
STEADY_FACTOR = 1.25
MIN_STEADY_WINDOWS = 3
# The speed may differ by this factor from the one that the server reports. It has another clock and
# doesn't include the time until the script receives a token.
SPEED_TOLERANCE = 1.05
# What is recorded after each token: the number of tokens, the time since the request, and totals
# since the start of the server.
STEP = ("tokens", "seconds", "read_bytes", "refaulted_bytes", "memory_wait_us", "io_wait_us")


class Failed(Exception):
    """An error that is printed as a single line."""


# ------------------------------------------------------------------------- the kernel's interfaces

def read_numbers(path):
    """Reads the lines of a file that have the form "name value" or "name: value"."""
    pairs = (line.replace(":", " ").split()[:2] for line in Path(path).read_text().splitlines())
    return {pair[0]: int(pair[1]) for pair in pairs if len(pair) == 2 and pair[1].isdigit()}


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unknown"


class CachestatRange(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint64), ("length", ctypes.c_uint64)]


class Cachestat(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64)
                for name in ("cached", "dirty", "writeback", "evicted", "recently_evicted")]


def cachestat(file):
    """Returns how many pages of an open file are in the page cache, and for how many the kernel
    remembers that it has evicted them."""
    whole_file, result = CachestatRange(0, 0), Cachestat()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(451, file.fileno(), ctypes.byref(whole_file), ctypes.byref(result), 0) != 0:
        error = os.strerror(ctypes.get_errno())
        raise Failed(f"cachestat failed: {error}. It needs Linux 6.5 or newer.")
    return result


def evict(model_files):
    """Removes the model from the page cache."""
    for path in model_files:
        with open(path, "rb") as file:
            for _ in range(50):
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                left = cachestat(file)
                # If the kernel remembers an eviction from an earlier run, it counts the next read
                # of that page as a refault.
                if left.cached == 0 and left.evicted == 0:
                    break
                time.sleep(0.1)
            else:
                raise Failed(f"{left.cached} pages of {path} can't be evicted. Another program is "
                             "probably using the model.")


def disk_settings(path):
    """Returns the directory in /sys that contains the settings of the disk with this file."""
    device = os.stat(path).st_dev
    block_device = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}").resolve()
    # The settings of a partition are those of its disk.
    for directory in (block_device / "queue", block_device.parent / "queue"):
        if directory.is_dir():
            return directory
    raise Failed(f"the read-ahead can't be set for the file system that contains {path}. Copy the "
                 "model to a local ext4 or xfs file system.")


@contextlib.contextmanager
def read_ahead(settings, kibibytes):
    """Changes the read-ahead of a disk. The kernel copies the setting into each file that is
    opened, so changing it back after the model was loaded doesn't affect the run."""
    setting = settings / "read_ahead_kb"
    before = setting.read_text()
    setting.write_text(str(kibibytes))
    try:
        yield
    finally:
        setting.write_text(before)


class Cgroup:
    """A new cgroup with a memory limit and without swap. None means no limit."""

    def __init__(self, limit_mib):
        self.path = Path(f"/sys/fs/cgroup/tensortop-ram-limit-{os.getpid()}")
        self.limit = "max" if limit_mib is None else str(limit_mib * MIB)

    def __enter__(self):
        self.path.mkdir()
        try:
            (self.path / "memory.max").write_text(self.limit)
            (self.path / "memory.swap.max").write_text("0")
        except OSError as error:
            self.path.rmdir()
            raise Failed(f"the memory limit can't be set: {error}. This needs cgroup v2 with the "
                         "memory controller.") from error
        return self

    def __exit__(self, *_):
        for _ in range(100):
            with contextlib.suppress(OSError):
                self.path.rmdir()
                return
            time.sleep(0.1)
        print(f"ERROR  {self.path} can't be removed. It still contains a process.", file=sys.stderr)

    def memory(self):
        return read_numbers(self.path / "memory.stat")

    def was_killed(self):
        return read_numbers(self.path / "memory.events").get("oom_kill", 0) > 0

    def waiting_us(self, resource):
        """Total time that the server's threads have waited for memory or for the disk, divided by
        the number of threads that were waiting or running (kernel/sched/psi.c)."""
        pressure = (self.path / f"{resource}.pressure").read_text()
        return int(re.search(r"some.*total=(\d+)", pressure)[1])


# -------------------------------------------------------------------------------------- the server

class Server:
    """llama-server in a cgroup. Exiting the context stops it."""

    def __init__(self, args, cgroup, options, log):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            self.port = unused.getsockname()[1]
        command = [args.server, "-m", args.model, "--device", "none", "-c", args.context,
                   "-t", args.threads, "-np", 1, "--no-warmup", "--cache-ram", 0, "--no-webui",
                   "--host", "127.0.0.1", "--port", self.port, *options, *args.options]
        self.command = [str(argument) for argument in command]
        self.cgroup, self.log, self.user = cgroup, log, sudo_user()

    def __enter__(self):
        def enter_cgroup():
            (self.cgroup.path / "cgroup.procs").write_text(str(os.getpid()))
            os.initgroups(self.user.pw_name, self.user.pw_gid)
            os.setgid(self.user.pw_gid)
            os.setuid(self.user.pw_uid)
            # Kills the server if this script is killed.
            ctypes.CDLL(None).prctl(1, signal.SIGKILL)

        with open(self.log, "wb") as log:
            self.process = subprocess.Popen(
                self.command, env=environment(self.command[0]), preexec_fn=enter_cgroup,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def request(self, method, path, body=None, timeout=5.0):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        body = None if body is None else json.dumps(body)
        connection.request(method, path, body, {"Content-Type": "application/json"})
        return connection.getresponse()

    def why_it_exited(self):
        if self.cgroup.was_killed():
            return "killed, out of memory"
        last_line = self.log.read_text(errors="replace").strip().rpartition("\n")[2]
        return f"exited with status {self.process.returncode}: {last_line[:200]}"

    def wait_until_loaded(self, seconds):
        """Returns None if the model was loaded, and otherwise what happened."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.process.poll() is not None:
                return self.why_it_exited()
            with contextlib.suppress(OSError):
                if self.request("GET", "/health").status == 200:
                    return None
            time.sleep(0.05)
        return f"still loading after {seconds} s"

    def step(self, tokens, start):
        """Returns the values of STEP."""
        read_bytes = read_numbers(f"/proc/{self.process.pid}/io")["read_bytes"]
        refaults = self.cgroup.memory()["workingset_refault_file"]
        return [tokens, round(time.monotonic() - start, 5), read_bytes,
                refaults * os.sysconf("SC_PAGE_SIZE"), self.cgroup.waiting_us("memory"),
                self.cgroup.waiting_us("io")]

    def generate(self, tokens, seconds):
        """Generates text with greedy sampling. Returns what happened, the text, the values of STEP
        after each token, and the speed according to the server."""
        messages = {"messages": [{"role": "user", "content": QUESTION}]}
        answer = self.request("POST", "/apply-template", messages, seconds)
        prompt = json.loads(answer.read()).get("prompt")
        if prompt is None:
            raise Failed("the server can't apply the chat template of the model.")
        body = {"prompt": prompt, "n_predict": tokens, "temperature": 0, "ignore_eos": True,
                "stream": True, "cache_prompt": False}
        result = {"text": "", "steps": [], "server_speed": None}
        start = time.monotonic()
        try:
            for line in self.request("POST", "/completion", body, seconds):
                event = json.loads(line[6:]) if line.startswith(b"data: {") else {}
                if event.get("stop"):
                    speed = event["timings"]["predicted_per_second"]
                    return {**result, "outcome": "finished", "server_speed": speed}
                # The server doesn't send a token that ends within a character, so an event can
                # stand for several tokens.
                if event.get("tokens"):
                    result["text"] += event["content"]
                    result["steps"].append(self.step(event["tokens_predicted"], start))
                if time.monotonic() - start > seconds:
                    break
        except (OSError, http.client.HTTPException):
            # Either a single token took too long, or the server has exited.
            time.sleep(0.5)
            if self.process.poll() is not None:
                return {**result, "outcome": self.why_it_exited()}
        return {**result, "outcome": f"stopped after {seconds} s"}


class Recorder:
    """`tensortop record`, attached to the server. It runs outside of the cgroup."""

    def __init__(self, program, server, out):
        self.process = subprocess.Popen(
            [program, "record", "-o", out, str(server.process.pid)], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def __enter__(self):
        messages = ""
        while "Recording process" not in messages:
            message = self.process.stderr.readline()
            if not message:
                raise Failed(f"tensortop can't record the server: {messages.strip()}")
            messages += message
        return self

    def __exit__(self, *_):
        # tensortop collects the disk reads of the last pass within a second.
        time.sleep(1.5)
        self.process.send_signal(signal.SIGINT)
        self.process.communicate(timeout=60)


# ---------------------------------------------------------------------------------------- the runs

def sudo_user():
    return pwd.getpwnam(os.environ.get("SUDO_USER", "root"))


def environment(server):
    """The environment of the server. The official release has its libraries next to the program."""
    return {"PATH": "/usr/bin:/bin", "HOME": sudo_user().pw_dir,
            "LD_LIBRARY_PATH": str(Path(server).resolve().parent)}


def parts_of(model):
    """Returns all files of a split model, or the only file of another one."""
    split = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", model.name)
    if not split:
        return [model]
    return [model.with_name(f"{split[1]}-{number:05}-of-{split[2]}.gguf")
            for number in range(1, int(split[2]) + 1)]


def setup_of(args, model_files):
    """Everything that affects the results and has to be the same for all runs in a directory."""
    output = subprocess.run([args.server, "--version"], capture_output=True, text=True,
                            check=False, env=environment(args.server))
    version = re.search(r"version: *(.*)", output.stdout + output.stderr)
    file_system = subprocess.run(["findmnt", "-n", "-o", "FSTYPE", "-T", model_files[0]],
                                 capture_output=True, text=True, check=True).stdout.strip()
    disk = disk_settings(model_files[0]).parent / "device/model"
    cpu = re.search(r"model name\s*: (.*)", read_text("/proc/cpuinfo"))
    huge_pages = read_text("/sys/kernel/mm/transparent_hugepage/enabled")
    return {
        "model": args.model.name,
        "model_bytes": sum(path.stat().st_size for path in model_files),
        "engine": version[1] if version else "unknown version",
        "options": args.options,
        "threads": args.threads,
        "context": args.context,
        "tokens": args.tokens,
        "read_ahead_kib": args.read_ahead,
        "file_system": file_system,
        "disk": read_text(disk),
        "kernel": platform.release(),
        "multi_gen_lru": read_text("/sys/kernel/mm/lru_gen/enabled"),
        "transparent_huge_pages": re.sub(r".*\[(.*)\].*", r"\1", huge_pages),
        "cpu": cpu[1] if cpu else platform.machine(),
        "cpus": os.cpu_count(),
        "ram_mib": read_numbers("/proc/meminfo")["MemTotal"] // 1024,
    }


def measure(args, model_files, limit, options, recording=None):
    """Runs the server once. Returns what is stored in runs.jsonl."""
    result = {"limit_mib": limit, "options": options, "is_recorded": recording is not None}
    evict(model_files)
    with contextlib.ExitStack() as stack:
        cgroup = stack.enter_context(Cgroup(limit))
        with read_ahead(disk_settings(model_files[0]), args.read_ahead):
            start = time.monotonic()
            server = stack.enter_context(Server(args, cgroup, options, args.out / "server.log"))
            problem = server.wait_until_loaded(args.timeout)
            result["load_seconds"] = round(time.monotonic() - start, 2)
        if problem:
            return {**result, "outcome": problem, "text": "", "steps": [], "server_speed": None}
        with contextlib.ExitStack() as recorder:
            if recording:
                recorder.enter_context(Recorder(args.tensortop, server, recording))
            result |= server.generate(args.tokens, args.timeout)
        memory = cgroup.memory()
        return {**result, "cached_bytes": memory["file"], "anonymous_bytes": memory["anon"]}


def name_of(limit, options):
    limit = "no limit" if limit is None else f"{limit} MiB"
    return limit if options else f"{limit}, default options"


def run(args):
    if os.geteuid() != 0:
        raise Failed("run it with sudo.")
    model_files = parts_of(args.model)
    setup = setup_of(args, model_files)
    args.out.mkdir(exist_ok=True)
    setup_file, runs_file = args.out / "setup.json", args.out / "runs.jsonl"
    if not setup_file.exists():
        setup_file.write_text(json.dumps(setup, indent=1) + "\n")
    elif json.loads(setup_file.read_text()) != setup:
        raise Failed(f"{args.out} contains runs with other options or from another machine. "
                     "Choose another directory.")
    runs_file.touch()
    earlier = [json.loads(line) for line in runs_file.read_text().splitlines()]
    first_round = max((run["round"] for run in earlier), default=0) + 1

    # Rounded to 16 MiB.
    default_limits = [round(setup["model_bytes"] * percent / 100 / MIB / 16) * 16
                      for percent in DEFAULT_LIMITS]
    limits = [None, *(args.limits or default_limits)]
    points = [(limit, ["--no-repack"]) for limit in limits] + [(None, [])]
    plan = [(number, *point, None) for number in range(first_round, first_round + args.rounds)
            for point in random.Random(number).sample(points, len(points))]
    recordings = {limit: args.out / f"{limit or 'no-limit'}.ttrec" for limit in limits}
    if args.tensortop:
        plan += [(first_round, limit, ["--no-repack"], file) for limit, file in recordings.items()
                 if not file.exists()]
    try:
        for count, (number, limit, options, recording) in enumerate(plan, 1):
            start = time.monotonic()
            result = {"round": number, **measure(args, model_files, limit, options, recording)}
            with open(runs_file, "a") as file:
                file.write(json.dumps(result) + "\n")
            tokens = result["steps"][-1][0] if result["steps"] else 0
            name = name_of(limit, options) + (", recorded" if recording else "")
            print(f"{count}/{len(plan)}  {name}: {result['outcome']}, {tokens} tokens, "
                  f"{time.monotonic() - start:.0f} s", flush=True)
        evict(model_files)
    finally:
        user = sudo_user()
        log = args.out / "server.log"
        for path in (args.out, setup_file, runs_file, log, *recordings.values()):
            if path.exists():
                os.chown(path, user.pw_uid, user.pw_gid)


# ---------------------------------------------------------------------------------- the evaluation

def rates(steps, first, last):
    """Averages between the first token and the last one, which are counted from 1."""
    begin, end = (next(step for step in steps if step[0] >= token) for token in (first, last))
    change = {name: after - before for name, before, after in zip(STEP, begin, end)}
    return {
        "speed": change["tokens"] / change["seconds"],
        "read_bytes": change["read_bytes"] / change["tokens"],
        "refaulted_bytes": change["refaulted_bytes"] / change["tokens"],
        # The two times overlap, because waiting for an evicted page can count as both.
        "waiting": max(change["io_wait_us"], change["memory_wait_us"]) / 1e6 / change["seconds"],
    }


def steady_from(steps, model_bytes):
    """Returns the token at which the steady state begins, or None if the run hasn't reached one."""
    tokens = steps[-1][0] if steps else 0
    starts = range(1, tokens - WINDOW + 1, WINDOW)
    reads = [rates(steps, start, start + WINDOW)["read_bytes"] for start in starts]
    for i in range(len(reads) - MIN_STEADY_WINDOWS + 1):
        # The constant is for runs that read almost nothing, where any difference is a large factor.
        if reads[i] <= STEADY_FACTOR * statistics.mean(reads[i + 1:]) + model_bytes / 1000:
            return starts[i]
    return None


def gibibytes(size):
    return f"{size / (1 << 30):.2f} GiB"


def usable_runs(runs, model_bytes):
    """Checks the runs. Returns the token from which on all of them are in a steady state, the
    usable runs, and a description of each problem."""
    usable, problems, starts = [], [], []
    # The text that most runs agree on. A run that was stopped early only has its beginning.
    texts = [run["text"] for run in runs if run["options"]]
    expected_text = max(texts, default="", key=lambda text: (
        sum(text.startswith(other) for other in texts), len(text)))
    # A text that repeats itself only needs a few experts.
    if repeated := re.search(r"(.{20,400}?)\1", expected_text, re.DOTALL):
        problems.append(f"The text repeats itself, so it's not typical: {repeated[1]!r}")
    for run in runs:
        name = f"{name_of(run['limit_mib'], run['options'])}, round {run['round']}"
        if run["outcome"] != "finished":
            problems.append(f"{name}: {run['outcome']}")
        if not run["steps"]:
            continue
        # With repacked weights, the results are rounded differently, which can change the text.
        if run["options"] and not expected_text.startswith(run["text"]):
            problems.append(f"{name}: not included, because most runs generated another text")
            continue
        speed = rates(run["steps"], 1, run["steps"][-1][0])["speed"]
        factor = speed / (run["server_speed"] or speed)
        if not 1 / SPEED_TOLERANCE < factor < SPEED_TOLERANCE:
            problems.append(f"{name}: not included, because the server reports a different speed "
                            f"({run['server_speed']:.2f} instead of {speed:.2f} tokens/s)")
            continue
        start = steady_from(run["steps"], model_bytes)
        if start is None:
            if run["outcome"] == "finished":
                problems.append(f"{name}: not included, because the disk reads did not settle")
            continue
        starts.append(start)
        usable.append(run)
    # The amount that a token reads depends on the text, so all runs are compared for the same part
    # of it.
    first = max(starts, default=1)
    return first, [run for run in usable if run["steps"][-1][0] >= first + WINDOW], problems


def point_of(run):
    """Returns the memory limit, and whether the weights are read from the mapped file."""
    return run["limit_mib"], bool(run["options"])


def summary(runs, first):
    """Returns the medians of the runs, and their lowest and highest speed."""
    results = [{**run, **rates(run["steps"], first, run["steps"][-1][0])} for run in runs]
    names = ("speed", "read_bytes", "waiting", "cached_bytes", "anonymous_bytes")
    speeds = [result["speed"] for result in results]
    return {"min_speed": min(speeds), "max_speed": max(speeds),
            **{name: statistics.median(result[name] for result in results) for name in names}}


def table(directory):
    setup = json.loads((directory / "setup.json").read_text())
    runs = [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
    runs = [run for run in runs if not run["is_recorded"]]
    first, usable, problems = usable_runs(runs, setup["model_bytes"])
    print(f"""{setup['model']}, {gibibytes(setup['model_bytes'])}
llama.cpp {setup['engine']}, {setup['threads']} threads, context of {setup['context']} tokens
Linux {setup['kernel']}, multi-gen LRU {setup['multi_gen_lru']}, \
huge pages {setup['transparent_huge_pages']}
{setup['file_system']}, disk model {setup['disk']}, read-ahead {setup['read_ahead_kib']} KiB
{setup['cpu']}, {setup['cpus']} CPUs, {gibibytes(setup['ram_mib'] * MIB)} of RAM

Tokens {first + 1} to {setup['tokens']} of the same text. Medians, and the range of the speeds.

   RAM limit   in page cache   other RAM            tokens/s   read per token   waiting  runs""")
    # First without a limit, then from the highest limit to the lowest.
    points = sorted({point_of(run) for run in runs}, key=lambda p: (p[1], -(p[0] or 1 << 40)))
    for limit, no_repack in points:
        name = "default" if not no_repack else "none" if limit is None else f"{limit} MiB"
        group = [run for run in usable if point_of(run) == (limit, no_repack)]
        count = f"{len(group)}/{sum(point_of(run) == (limit, no_repack) for run in runs)}"
        if not group:
            print(f"{name:>12}{'-':>16}{'-':>12}{'-':>20}{'-':>17}{'-':>10}{count:>6}")
            continue
        point = summary(group, first)
        speed = f"{point['speed']:.1f} ({point['min_speed']:.1f} to {point['max_speed']:.1f})"
        print(f"{name:>12}{gibibytes(point['cached_bytes']):>16}"
              f"{point['anonymous_bytes'] / MIB:>8.0f} MiB{speed:>20}"
              f"{point['read_bytes'] / MIB:>13.1f} MiB{point['waiting']:>10.0%}{count:>6}")
    print("""
"default" stands for the default options without a limit. Most weights are then repacked copies,
which count as other RAM. "waiting" is the average share of the server's threads that wait for the
disk or for memory. The others often have to wait for these threads, which isn't included.""")
    if problems:
        print("\n" + "\n".join(problems))


def limit_list(text):
    return [int(limit) for limit in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", help="run the server with each limit")
    command.add_argument("--server", required=True, help="path of llama-server")
    command.add_argument("--model", required=True, type=Path,
                         help="GGUF file. For a split model, any of its parts")
    command.add_argument("--out", required=True, type=Path,
                         help="directory for the results. It is created if it doesn't exist")
    command.add_argument("--limits", type=limit_list, metavar="MIB,...",
                         help="default: 50 to 100 %% of the size of the model")
    command.add_argument("--rounds", type=int, default=5,
                         help="number of runs for each limit (default: 5)")
    command.add_argument("--tokens", type=int, default=161,
                         help="number of tokens to generate (default: 161)")
    command.add_argument("--threads", type=int, default=4, help="default: 4")
    command.add_argument("--context", type=int, default=1024,
                         help="size of the context and so of the KV cache (default: 1024)")
    command.add_argument("--read-ahead", type=int, default=128, metavar="KIB",
                         help="read-ahead of the disk (default: 128, like the kernel's)")
    command.add_argument("--timeout", type=int, default=300, metavar="SECONDS",
                         help="for loading the model and for generating the text (default: 300)")
    command.add_argument("--tensortop", metavar="PROGRAM",
                         help="also record each limit with this tensortop, in one more run")
    command.add_argument("options", nargs="*", help="more options for the server, after --")
    commands.add_parser("table", help="print the results").add_argument("directory", type=Path)
    args = parser.parse_args()
    # An exception stops the server and restores the read-ahead. Without a handler, these signals
    # would end the script immediately.
    def stop(number, _):
        sys.exit(f"ERROR  stopped by {signal.Signals(number).name}")
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, stop)
    if args.command == "run":
        run(args)
        table(args.out)
    else:
        table(args.directory)


if __name__ == "__main__":
    try:
        main()
    except (Failed, OSError) as error:
        sys.exit(f"ERROR  {error}")
    except KeyboardInterrupt:
        sys.exit("ERROR  stopped by Ctrl+C")
