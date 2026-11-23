"""Build notebooks/kaggle_grpo_single_process_hf_backup.ipynb from kaggle_grpo_single_process.ipynb.

    python notebooks/build_kaggle_single_process.py            # builds the base notebook first
    python notebooks/build_kaggle_single_process_hf_backup.py

Same notebook, plus output saving that survives an interactive Kaggle session:
  * every run writes to its own timestamped folder (/kaggle/working/runs/<RUN_ID>), never over an older run;
  * a backup function pushes that folder (adapters, metrics, eval files, logs, MLflow database) to the private
    Hugging Face repo, at the start, after every dev eval, on every checkpoint save, and at the end;
  * the training call is wrapped in try/finally, so a crash or a manual stop still uploads what exists.
Each edit asserts that the text it replaces is present exactly once, so a changed base notebook fails loudly.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "kaggle_grpo_single_process.ipynb"
OUT = HERE / "kaggle_grpo_single_process_hf_backup.ipynb"
HF_REPO = "NTaylor/triage-gym-checkpoints"


def sub(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"expected exactly one match for: {old[:70]!r} (found {src.count(old)})"
    return src.replace(old, new)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }  # fmt: skip


BACKUP_MD = f"""
## 1a. Output backup to Hugging Face (private repo `{HF_REPO}`)
Kaggle keeps `/kaggle/working` only if the session finishes cleanly, so this notebook does not rely on that.
- Each run writes to its own folder `runs/<RUN_ID>` (a timestamp), so a new run never overwrites an old one.
- `backup(tag)` uploads that folder to `kaggle-runs/<RUN_ID>/` in the repo: at the start, after every dev eval,
  on every checkpoint save, if training crashes or is interrupted, and at the end. Uploads skip unchanged files.
- Needs a Kaggle secret named `HF_TOKEN` (Add-ons > Secrets, attached to this notebook) with write access.
  The cell fails now, not after an hour of training, if the token or the repo does not work.
- A failed upload during training prints a warning and training goes on; the next backup retries it.
"""

BACKUP_CODE = f"""
import json, sqlite3, time
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi

HF_REPO = "{HF_REPO}"
HF_PREFIX = f"kaggle-runs/{{RUN_ID}}"
try:
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
assert os.environ.get("HF_TOKEN"), "No HF_TOKEN. Add a Kaggle secret HF_TOKEN (write access) and attach it to this notebook."
hf = HfApi(token=os.environ["HF_TOKEN"])
hf.create_repo(HF_REPO, repo_type="model", private=True, exist_ok=True)   # fails here if the token cannot write
BACKUP_IGNORE = ["mlflow.db", "mlflow.db-*", "**/optimizer.pt", "**/rng_state*", "**/scheduler.pt"]

def backup(tag, strict=False):
    # Push OUT to the HF repo. Never raises unless strict=True, so a network blip cannot kill training.
    try:
        json.dump({{"run_id": RUN_ID, "last_backup": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": SMOKE, "steps": STEPS}},
                  open(f"{{OUT}}/RUN_INFO.json", "w"))
        if os.path.exists(f"{{OUT}}/mlflow.db"):      # copy the live database safely; a plain file copy can catch it mid-write
            src, dst = sqlite3.connect(f"{{OUT}}/mlflow.db"), sqlite3.connect(f"{{OUT}}/mlflow-snapshot.db")
            src.backup(dst); src.close(); dst.close()
            hf.upload_file(path_or_fileobj=f"{{OUT}}/mlflow-snapshot.db", path_in_repo=f"{{HF_PREFIX}}/mlflow.db", repo_id=HF_REPO, repo_type="model")
        hf.upload_folder(folder_path=OUT, path_in_repo=HF_PREFIX, repo_id=HF_REPO, repo_type="model",
                         ignore_patterns=BACKUP_IGNORE + ["mlflow-snapshot.db"], commit_message=f"{{RUN_ID}}: {{tag}}")
        print(f"[backup] {{tag}} -> hf.co/{{HF_REPO}}/tree/main/{{HF_PREFIX}}", flush=True)
        return True
    except Exception as e:
        if strict: raise
        print(f"[backup] WARNING: {{tag}} failed ({{type(e).__name__}}: {{e}}); will retry at the next backup", flush=True)
        return False

backup("start", strict=True)
"""

TRAIN_OLD = """trainer.train()
trainer.save_model(f"{OUT}/grpo/final")        # the LoRA adapter after the last step
"""
TRAIN_NEW = """try:
    trainer.train()
    trainer.save_model(f"{OUT}/grpo/final")        # the LoRA adapter after the last step
except BaseException as e:                         # includes KeyboardInterrupt (the Stop button)
    print(f"[training] stopped early: {type(e).__name__}: {e}", flush=True)
    try: trainer.save_model(f"{OUT}/grpo/interrupted")    # whatever the adapter holds right now
    except Exception as e2: print("[training] could not save the adapter:", e2)
    if TRACKER == "mlflow":
        try: mlflow.end_run("FAILED")
        except Exception: pass
    raise
finally:
    backup("training-end (finished, crashed or interrupted)")
"""

CALLBACK_OLD = "early = DevEarlyStopping(PATIENCE)\n"
CALLBACK_NEW = '''class BackupCallback(TrainerCallback):
    # Added after DevEarlyStopping, so each dev eval and best-adapter copy is already on disk when this runs.
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % EVAL_EVERY == 0: backup(f"step {state.global_step}")
    def on_save(self, args, state, control, **kw):
        backup(f"checkpoint step {state.global_step}")

early = DevEarlyStopping(PATIENCE)
'''


def build() -> None:
    nb = json.loads(BASE.read_text())
    cells = nb["cells"]

    def find(prefix: str) -> dict:
        hits = [c for c in cells if "".join(c["source"]).startswith(prefix)]
        assert len(hits) == 1, f"expected one cell starting with {prefix!r}, found {len(hits)}"
        return hits[0]

    def edit(cell: dict, old: str, new: str) -> None:
        cell["source"] = sub("".join(cell["source"]), old, new).splitlines(True)

    # settings: a unique folder per run
    c = find("import os, subprocess, socket")
    edit(c, "import os, subprocess, socket\n", "import os, subprocess, socket, time\n")
    edit(c, 'OUT = "/kaggle/working/out"\nos.makedirs(OUT, exist_ok=True)\n',
         'RUN_ID = time.strftime("%Y%m%d-%H%M%S")      # one folder per run, so no run overwrites another\n'
         'OUT = f"/kaggle/working/runs/{RUN_ID}"\nos.makedirs(OUT, exist_ok=False)\nprint("this run writes to", OUT)\n')

    # memory: the first full run hit a CUDA OOM in the backward pass on GPU 0 at step 4 (14.5 GiB card, 13.6 in use)
    edit(find("import os, subprocess, socket"), 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
         'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # less fragmentation; must be set before torch loads CUDA\n'
         'os.environ["CUDA_VISIBLE_DEVICES"] = "0"')
    edit(find("import random\nfrom datasets import Dataset"), "        vllm_gpu_memory_utilization=0.35,\n",
         "        vllm_gpu_memory_utilization=0.35,\n"
         "        vllm_enable_sleep_mode=True,                               # frees vLLM's ~5 GB on GPU 0 while the optimiser step runs (the OOM happened there)\n")

    # fail in seconds, not after the 10 minute install, when the HF_TOKEN secret is missing
    edit(find("import os, subprocess, socket"), 'print("2 GPUs and internet OK")\n',
         'print("2 GPUs and internet OK")\n'
         'try:\n    from kaggle_secrets import UserSecretsClient\n    UserSecretsClient().get_secret("HF_TOKEN")\n'
         'except Exception:\n    raise SystemExit("No HF_TOKEN secret. Add-ons > Secrets > add HF_TOKEN (write access) and tick Attached, then run again.")\n'
         'print("HF_TOKEN secret found")\n')

    # install cell: versions file lives in the run folder
    c = find("EXTRA = ")
    edit(c, "!pip freeze > /kaggle/working/out/versions.txt\n!grep -i -E \"^(vllm|trl|transformers|peft|torch|accelerate)==\" /kaggle/working/out/versions.txt",
         '!pip freeze > {OUT}/versions.txt\n!grep -i -E "^(vllm|trl|transformers|peft|torch|accelerate)==" {OUT}/versions.txt')

    # backup cell goes right after the install cell
    i = cells.index(c)
    cells[i + 1 : i + 1] = [md(BACKUP_MD), code(BACKUP_CODE)]

    # unique MLflow run name
    c = find("REPORT_TO = [")
    edit(c, "RUN_NAME = f\"triage-grpo-{'smoke' if SMOKE else 'trial'}\"",
         "RUN_NAME = f\"triage-grpo-{'smoke' if SMOKE else 'trial'}-{RUN_ID}\"")

    # training cell
    c = find("import random\nfrom datasets import Dataset")
    edit(c, CALLBACK_OLD, CALLBACK_NEW)
    edit(c, "trainer.add_callback(early)\n", "trainer.add_callback(early)\ntrainer.add_callback(BackupCallback())\n")
    edit(c, TRAIN_OLD, TRAIN_NEW)

    # after the final eval and at the very end
    c = find("best_dir = ")
    edit(c, "    mlflow.end_run()", "    mlflow.end_run()\nbackup(\"final eval\")")
    c = find("sim_proc.terminate(); pol_proc.terminate()")
    edit(c, "sim_proc.terminate(); pol_proc.terminate()\n",
         "sim_proc.terminate(); pol_proc.terminate()\nbackup(\"complete\", strict=True)\n"
         "print(\"Everything is saved at https://huggingface.co/\" + HF_REPO + \"/tree/main/\" + HF_PREFIX)\n")

    # intro: say what is different
    c = find("# Triage agent: GRPO")
    c["source"] = ("".join(c["source"]) + "\n\n**This variant** (`hf_backup`) saves its outputs to a private Hugging Face repo "
                   "during training and keeps every run in its own folder. See section 1a.\n").splitlines(True)

    OUT.write_text(json.dumps(nb, indent=1))
    print(f"wrote {OUT} with {len(cells)} cells")


if __name__ == "__main__":
    build()
