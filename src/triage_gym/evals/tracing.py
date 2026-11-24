"""Keep and browse every generated text: Inspect logs are the source of truth.

    uv run python -m triage_gym.evals.tracing diagnose logs/teacher/*.eval     # why no decision?
    uv run python -m triage_gym.evals.tracing push logs/teacher --run-id teacher-1 [--watch 60]
    uv run python -m triage_gym.evals.tracing pull teacher-1 --dest logs/pulled
    uv run python -m triage_gym.evals.tracing mlflow logs/pulled/*.eval         # needs the `tracking` extra

Three layers, see docs/tracing.md: Inspect logs (every message, model call, score), a private HF dataset
that keeps them past the life of a container, and MLflow (runs, metrics and one trace per episode) as the
browsable UI. Nothing here calls a model.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

DEFAULT_TRACES_REPO = "NTaylor/triage-gym-traces"  # private HF dataset repo
SCORE_KEYS = ("reward", "correct", "red_flag_recall")


def end_reason(episode: dict[str, Any] | None, error: bool = False) -> str:
    """Why an episode ended: `decided`, `error`, or a `no_decision:` reason.

    `no_decision:out_of_turns` means the agent kept asking until `max_turns`; `no_decision:invalid_format`
    means the last reply was not a valid ASK or DISPOSE; `no_decision:invalid_then_asking` means some replies
    were invalid (or a `dispose` was rejected) but the last was a question; `no_decision:no_episode` means the
    solver never wrote a ledger (crash before the first turn).
    """
    if error:
        return "error"
    if episode is None:
        return "no_decision:no_episode"
    if episode.get("disposition") is not None:
        return "decided"
    turns = episode.get("turns") or []
    if turns and turns[-1].get("action") == "invalid":
        return "no_decision:invalid_format"
    if episode.get("n_invalid", 0) > 0:
        return "no_decision:invalid_then_asking"  # e.g. a rejected `dispose`, then questions until the end
    return "no_decision:out_of_turns"


def sample_summary(sample: Any) -> dict[str, Any]:
    """One row per episode: ids, axes, end reason and scores. `sample` is an Inspect EvalSample."""
    meta = sample.metadata or {}
    episode = meta.get("episode")
    score = (sample.scores or {}).get("triage_score")
    values = score.value if score is not None and isinstance(score.value, dict) else {}
    turns = (episode or {}).get("turns") or []
    return {
        "case_id": str(sample.id),
        "epoch": sample.epoch,
        "persona": meta.get("persona"),
        "end": end_reason(episode, error=sample.error is not None),
        "n_turns": len(turns),
        "n_invalid": (episode or {}).get("n_invalid", sum(t.get("action") == "invalid" for t in turns)),
        "n_questions": (episode or {}).get("n_questions", 0),
        **{k: values.get(k) for k in SCORE_KEYS},
    }


def read_summaries(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    from inspect_ai.log import read_eval_log

    rows = []
    for path in paths:
        for sample in read_eval_log(str(path)).samples or []:
            rows.append({"log": Path(path).name, **sample_summary(sample)})
    return rows


def diagnose(rows: Sequence[dict[str, Any]]) -> str:
    """Text table of end reasons, with the case ids behind each no-decision reason."""
    if not rows:
        return "no samples"
    counts = Counter(r["end"] for r in rows)
    lines = [f"{len(rows)} episodes", ""]
    for reason, n in counts.most_common():
        lines.append(f"{reason:32s} {n:4d}  {n / len(rows):6.1%}")
    for reason in sorted(r for r in counts if r != "decided"):
        ids = sorted({f"{r['case_id']}/{r['persona']}" for r in rows if r["end"] == reason})
        lines += ["", f"{reason}: {', '.join(ids[:15])}{' ...' if len(ids) > 15 else ''}"]
    invalid = sum(r["n_invalid"] for r in rows)
    lines += [
        "",
        f"invalid replies in total: {invalid}; mean turns: {sum(r['n_turns'] for r in rows) / len(rows):.1f}",
    ]
    return "\n".join(lines)


# --- Hugging Face: keep logs beyond the container -------------------------------------------------


class DatasetHub(Protocol):
    def create_repo(self, *, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> object: ...
    def upload_folder(
        self, *, repo_id: str, repo_type: str, folder_path: str, path_in_repo: str, allow_patterns: list[str]
    ) -> object: ...


def push_logs(hub: DatasetHub, repo_id: str, run_id: str, folder: Path) -> None:
    """Upload `*.eval` files under `inspect/<run_id>/`. Re-uploading unchanged files is cheap."""
    hub.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    hub.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(folder),
        path_in_repo=f"inspect/{run_id}",
        allow_patterns=["*.eval"],
    )


def pull_logs(repo_id: str, run_id: str, dest: Path) -> list[Path]:
    """Download a run's logs; exits with a one-line hint on a missing login or an unknown run id."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=f"inspect/{run_id}/*.eval",
            local_dir=str(dest),
        )
    except HfHubHTTPError as err:
        status = getattr(err.response, "status_code", None)
        if status in (401, 403, 404):
            raise SystemExit(
                f"cannot read {repo_id} (HTTP {status}): log in with `hf auth login` or set HF_TOKEN, "
                "and check the repo name"
            ) from None
        raise
    found = sorted((dest / "inspect" / run_id).glob("*.eval"))
    if not found:
        raise SystemExit(f"no logs for run id {run_id!r} in {repo_id}; list runs with `tracing runs`")
    return found


def list_runs(repo_id: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    return sorted({f.split("/")[1] for f in files if f.startswith("inspect/") and f.endswith(".eval")})


# --- MLflow: runs, metrics and one trace per episode ----------------------------------------------


def _text(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def _ns(value: Any) -> int | None:
    """Epoch nanoseconds from a datetime or ISO string (Inspect uses both); None if missing."""
    if not value:
        return None
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return int(moment.timestamp() * 1e9)


def _messages(model_input: Sequence[Any]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": _text(m.text)} for m in model_input]


def log_eval_to_mlflow(
    log_path: str | Path, experiment: str = "triage-gym", max_samples: int | None = None
) -> str:
    """Import one Inspect log: a run with params and metrics, plus a trace per episode. Returns the run id.

    Idempotent: a log whose `eval_id` is already in the experiment is skipped. Each trace has a root span
    for the episode and one LLM span per model call (agent, simulated patient, matcher), with real
    timestamps and token usage, so latency and the exact text of every call are visible in the UI.
    """
    import mlflow
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(log_path), resolve_attachments=True)
    mlflow.set_experiment(experiment)
    existing = mlflow.search_runs(filter_string=f"tags.eval_id = '{log.eval.eval_id}'", output_format="list")
    if existing:
        return str(existing[0].info.run_id)

    samples = log.samples or []
    rows = [sample_summary(s) for s in samples]
    run_name = f"{log.eval.task}:{log.eval.model}:{Path(log_path).stem}"[:250]
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"eval_id": log.eval.eval_id, "status": log.status, "log_file": Path(log_path).name})
        task_args = {k: str(v) for k, v in (log.eval.task_args or {}).items()}
        mlflow.log_params({"task": log.eval.task, "model": log.eval.model, **task_args})
        if rows:
            n = len(rows)
            mlflow.log_metric("n_episodes", n)
            mlflow.log_metric("decided_rate", sum(r["end"] == "decided" for r in rows) / n)
            mlflow.log_metric("no_decision_rate", sum(r["end"].startswith("no_decision") for r in rows) / n)
            for key in SCORE_KEYS:
                vals = [float(r[key]) for r in rows if r[key] is not None]
                if vals:
                    mlflow.log_metric(f"mean_{key}", sum(vals) / len(vals))
            mlflow.log_table({k: [r[k] for r in rows] for k in rows[0]}, "episodes.json")
        for sample in samples[:max_samples]:
            _trace_sample(mlflow, sample, run.info.run_id)
        return str(run.info.run_id)


def _trace_sample(mlflow: Any, sample: Any, run_id: str) -> None:
    from inspect_ai.event import ModelEvent

    summary = sample_summary(sample)
    root = mlflow.start_span_no_context(
        name=f"episode {sample.id}",
        span_type="AGENT",
        inputs={"case_id": summary["case_id"], "opening": _text(sample.input)},
        start_time_ns=_ns(sample.started_at),
        tags={k: str(summary[k]) for k in ("case_id", "persona", "end")},
        metadata={"mlflow.sourceRun": run_id},
    )
    for event in sample.events or []:
        if not isinstance(event, ModelEvent):
            continue
        call = mlflow.start_span_no_context(
            name=f"{event.role or 'agent'}:{event.model}",
            span_type="CHAT_MODEL",
            parent_span=root,
            inputs={"messages": _messages(event.input)},
            attributes={"model": event.model, "role": event.role or "agent"},
            start_time_ns=_ns(event.timestamp),
        )
        usage = event.output.usage
        if usage is not None:
            call.set_attribute(
                "mlflow.chat.tokenUsage",
                {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                },
            )
        end = _ns(event.completed or event.timestamp)
        if event.error:
            call.end(status="ERROR", outputs={"error": event.error}, end_time_ns=end)
        else:
            call.end(outputs={"completion": event.output.completion}, end_time_ns=end)
    outputs = {k: summary[k] for k in ("end", "reward", "correct", "red_flag_recall", "n_turns", "n_invalid")}
    outputs["transcript"] = [{"role": m.role, "content": _text(m.text)} for m in sample.messages]
    root.end(
        status="OK" if summary["end"] == "decided" else "ERROR",
        outputs=outputs,
        end_time_ns=_ns(sample.completed_at),
    )


# --- CLI -------------------------------------------------------------------------------------------


def _logs_in(path: Path) -> list[Path]:
    return sorted(path.rglob("*.eval")) if path.is_dir() else [path]


def run_with_push(run_id: str, repo: str, inspect_args: list[str], every: int) -> int:
    """Run `inspect eval ... --log-dir logs/<run_id>` and keep the logs on the Hub, even if the eval fails."""
    import subprocess
    import threading

    from huggingface_hub import HfApi

    folder = Path("logs") / run_id
    api = HfApi()
    done = threading.Event()

    def push() -> None:
        if any(folder.glob("*.eval")):
            push_logs(api, repo, run_id, folder)

    def loop() -> None:
        while not done.wait(every):
            try:
                push()
            except Exception as err:  # a failed upload must not kill the eval
                print(f"trace upload failed, will retry: {err}", flush=True)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        code = subprocess.call(["inspect", "eval", *inspect_args, "--log-dir", str(folder)])
    finally:
        done.set()
        thread.join()
        push()
        print(f"logs pushed to {repo} inspect/{run_id}", flush=True)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose", help="end-reason table for Inspect logs")
    d.add_argument("logs", nargs="+")
    p = sub.add_parser("push", help="upload *.eval files to the private HF dataset")
    p.add_argument("folder", type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--repo", default=os.environ.get("TRIAGE_TRACES_REPO", DEFAULT_TRACES_REPO))
    p.add_argument("--watch", type=int, default=0, help="repeat every N seconds until interrupted")
    q = sub.add_parser("pull", help="download a run's logs")
    q.add_argument("run_id")
    q.add_argument("--repo", default=os.environ.get("TRIAGE_TRACES_REPO", DEFAULT_TRACES_REPO))
    q.add_argument("--dest", type=Path, default=Path("logs/pulled"))
    r = sub.add_parser("run", help="run `inspect eval`, pushing its logs to the Hub as it goes")
    r.add_argument("run_id")
    r.add_argument("--repo", default=os.environ.get("TRIAGE_TRACES_REPO", DEFAULT_TRACES_REPO))
    r.add_argument("--every", type=int, default=60, help="seconds between uploads while the eval runs")
    r.add_argument("inspect_args", nargs=argparse.REMAINDER, help="after `--`: arguments for `inspect eval`")
    ls = sub.add_parser("runs", help="list run ids in the traces dataset")
    ls.add_argument("--repo", default=os.environ.get("TRIAGE_TRACES_REPO", DEFAULT_TRACES_REPO))
    m = sub.add_parser("mlflow", help="import logs into MLflow (MLFLOW_TRACKING_URI, default ./mlruns.db)")
    m.add_argument("logs", nargs="+", type=Path)
    m.add_argument("--experiment", default="triage-gym")
    args = ap.parse_args(argv)

    if args.cmd == "diagnose":
        print(diagnose(read_summaries(args.logs)))
    elif args.cmd == "push":
        from huggingface_hub import HfApi

        api = HfApi()
        while True:
            push_logs(api, args.repo, args.run_id, args.folder)
            print(f"pushed {args.folder} to {args.repo} inspect/{args.run_id}", flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)
    elif args.cmd == "run":
        return run_with_push(args.run_id, args.repo, [a for a in args.inspect_args if a != "--"], args.every)
    elif args.cmd == "runs":
        print("\n".join(list_runs(args.repo)))
    elif args.cmd == "pull":
        for path in pull_logs(args.repo, args.run_id, args.dest):
            print(path)
    else:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))
        for log_path in (p for arg in args.logs for p in _logs_in(arg)):
            print(log_path, log_eval_to_mlflow(log_path, args.experiment))
        print("browse with: uv run mlflow ui --backend-store-uri sqlite:///mlruns.db")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
