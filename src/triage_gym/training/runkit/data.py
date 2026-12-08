"""Find and split the data a run needs: case YAML (in the repo) and the SFT episode files (private, found by
name)."""

from __future__ import annotations

import glob
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from triage_gym.core.cases import Case, load_cases
from triage_gym.training.runkit.config import RunConfig

LEGACY_NAMES = {"sft-think.jsonl": "sft-think-v5.jsonl"}


def load_split(cfg: RunConfig, split: str) -> list[Case]:
    """`train` or `dev` under `cfg.cases_dir`. Held-out folders are refused."""
    if "heldout" in split:
        raise SystemExit("held-out cases must never be used for training or tuning")
    folder = Path(cfg.cases_dir) / split
    if not list(folder.glob("*.yaml")):
        found = [Path(d) for d in glob.glob(f"/kaggle/input/**/{split}", recursive=True) if Path(d).is_dir()]
        if not found:
            raise SystemExit(
                f"no cases in {folder}; set cases_dir, or attach the dataset with the case folders"
            )
        folder = found[0]
    return load_cases(folder)


def find_sft_files(cfg: RunConfig, dest: Path) -> dict[str, Path]:
    """Find the SFT jsonl files in `sft_data_dirs` (loose or in `sft-data.zip`) and copy them to `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    for root in cfg.sft_data_dirs:
        for z in glob.glob(f"{root}/**/sft-data.zip", recursive=True):
            zipfile.ZipFile(z).extractall(dest)
        for f in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            if Path(f).name in cfg.sft_files and not (dest / Path(f).name).exists():
                shutil.copy(f, dest)
    for new, old in LEGACY_NAMES.items():  # the Kaggle dataset still holds the files under their old names
        if new in cfg.sft_files and not (dest / new).exists():
            for f in glob.glob(f"{dest}/{old}") + [
                g for r in cfg.sft_data_dirs for g in glob.glob(f"{r}/**/{old}", recursive=True)
            ]:
                shutil.copy(f, dest / new)
                break
    missing = [n for n in cfg.sft_files if not (dest / n).exists()]
    wanted = [n for n in missing if n in cfg.sft_hub_files]
    if wanted:
        from huggingface_hub import hf_hub_download

        for n in wanted:
            got = hf_hub_download(
                cfg.sft_hub_repo, cfg.sft_hub_files[n], repo_type="dataset", revision=cfg.sft_hub_revision
            )
            shutil.copy(got, dest / n)
        missing = [n for n in cfg.sft_files if not (dest / n).exists()]
    if missing:
        raise SystemExit(
            f"missing SFT files {missing}. Looked in {cfg.sft_data_dirs}. The MTMedDialog files are private: "
            "put them (or sft-data.zip) in the attached Kaggle dataset, or in data/ locally."
        )
    return {n: dest / n for n in cfg.sft_files}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def in_validation(case_id: str) -> bool:
    """5% of the synthetic cases go to validation, chosen by case id so a case never straddles the split."""
    return int(hashlib.sha1(case_id.encode()).hexdigest(), 16) % 100 < 5


CLOSING_TURN = "Your triage decision has been recorded. Please follow the advice above."


def add_closing_turn(row: dict[str, Any]) -> dict[str, Any]:
    """The episode with a short sign-off after the final `dispose` reply, so the model learns to end its turn.

    Episodes that already end in an assistant message, or do not end in a `dispose` reply, are left alone.
    """
    last = row["messages"][-1] if row["messages"] else {}
    if last.get("role") != "tool" or last.get("name") != "dispose":
        return row
    return {**row, "messages": [*row["messages"], {"role": "assistant", "content": CLOSING_TURN}]}


def sft_splits(
    cfg: RunConfig, files: dict[str, Path], smoke: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mtmed_train, mtmed_val, synthetic = (
        read_jsonl(files[n]) for n in (cfg.sft_mtmed_train, cfg.sft_mtmed_val, cfg.sft_synthetic)
    )
    train = mtmed_train + [r for r in synthetic if not in_validation(r["case_id"])]
    val = mtmed_val + [r for r in synthetic if in_validation(r["case_id"])]
    if cfg.sft_closing_turn:
        train, val = [add_closing_turn(r) for r in train], [add_closing_turn(r) for r in val]
    random.Random(cfg.seed).shuffle(train)
    return (train[:48], val[:12]) if smoke else (train, val)


def level_of(episode: dict[str, Any]) -> str:
    calls = [
        m["tool_calls"][0]["function"]
        for m in episode["messages"]
        if m["role"] == "assistant"
        and m.get("tool_calls")
        and m["tool_calls"][0]["function"]["name"] == "dispose"
    ]
    if not calls:
        return "none"
    args = calls[-1]["arguments"]
    return str((json.loads(args) if isinstance(args, str) else args)["level"])


def describe(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(map(level_of, rows)))
