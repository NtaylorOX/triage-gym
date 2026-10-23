"""Script text shared by remote launchers: clone the repo, install it, run the job command.

Each launcher prepends its own way of getting secrets into the environment (HF_TOKEN, GH_TOKEN).
"""

from __future__ import annotations

from triage_gym.gpu.spec import JobSpec

TAIL = """\
import os, subprocess, sys

gh = os.environ["GH_TOKEN"]
url = {repo_url!r}.replace("https://", f"https://x-access-token:{{gh}}@")
subprocess.run(["git", "clone", "--branch", {repo_ref!r}, url, "repo"], check=True)
os.chdir("repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".{extras}"], check=True)
os.environ["TRIAGE_RUN_ID"] = {run_id!r}
os.environ["TRIAGE_HUB_REPO"] = {hub_repo!r}
sys.exit(subprocess.run({command!r}, shell=True).returncode)
"""

LOCAL_TAIL = """\
import os, subprocess, sys

os.chdir("/root/repo")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".{extras}"], check=True)
os.environ["TRIAGE_RUN_ID"] = {run_id!r}
os.environ["TRIAGE_HUB_REPO"] = {hub_repo!r}
sys.exit(subprocess.run({command!r}, shell=True).returncode)
"""


def local_tail(spec: JobSpec) -> str:
    """Like `tail`, but for a launcher that ships the checkout into the container: no clone, no GH_TOKEN."""
    return LOCAL_TAIL.format(
        extras=f"[{','.join(spec.pip_extras)}]" if spec.pip_extras else "",
        run_id=spec.run_id,
        hub_repo=spec.hub_repo,
        command=spec.command,
    )


def tail(spec: JobSpec) -> str:
    return TAIL.format(
        repo_url=spec.repo_url,
        repo_ref=spec.repo_ref,
        extras=f"[{','.join(spec.pip_extras)}]" if spec.pip_extras else "",
        run_id=spec.run_id,
        hub_repo=spec.hub_repo,
        command=spec.command,
    )
