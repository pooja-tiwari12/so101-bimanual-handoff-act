import re
import subprocess
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path

assert Path(sys.prefix).resolve() == Path(".venv").resolve(), (
    "Activate the project .venv first."
)

repo = Path("../lerobot").resolve()
project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
optional = project.get("optional-dependencies", {})

extras = [
    name for name in
    ("feetech", "core_scripts", "training", "dataset", "hardware", "viz")
    if name in optional
]
if "feetech" not in extras:
    raise SystemExit("Feetech dependency group missing; paste this output.")

requirements = list(project.get("dependencies", []))
for name in extras:
    requirements.extend(optional[name])

cpu_requirements = list(dict.fromkeys(
    requirement for requirement in requirements
    if re.match(r"^(torch|torchvision|torchcodec)\b", requirement)
))
if not cpu_requirements:
    raise SystemExit("PyTorch requirements missing; paste this output.")

def install(*arguments):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", *arguments],
        check=True,
    )

install("--upgrade", "pip")
install(
    "--index-url", "https://download.pytorch.org/whl/cpu",
    *cpu_requirements,
)

pins = [
    f"{package.metadata['Name']}=={package.version}"
    for package in distributions()
    if package.metadata["Name"].lower() in
    {"torch", "torchvision", "torchcodec"}
]
constraints = Path("configs/cpu-constraints.txt")
constraints.write_text("\n".join(pins) + "\n")

install(
    "--constraint", str(constraints),
    f"{repo}[{','.join(extras)}]",
)

subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
print("\nINSTALLATION COMPLETE")
