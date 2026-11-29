"""Run synthetic experiments (Figures 2-4 of the paper) on any OS.

    python experiments/synthetic/run.py configs/ope_sample_size_comparison.yaml
    python experiments/synthetic/run.py --all            # all six configs in parallel

Results go to output/<config name>_results/ (existing files there are removed).
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "configs"


def resolve_config(arg: str) -> Path:
    for cand in (Path(arg), HERE / arg, CONFIG_DIR / arg, CONFIG_DIR / f"{arg}.yaml"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Config not found: {arg}")


def command(config: Path, output_root: Path) -> list:
    name = config.stem
    if name.startswith("ope_"):
        script = HERE / "run_ope.py"
    elif name.startswith("opl_"):
        script = HERE / "run_opl.py"
    else:
        raise ValueError(f"config name must start with ope_ or opl_: {name}")
    out = output_root / f"{name}_results"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    return [sys.executable, str(script), "--config", str(config),
            "--output-root", str(output_root), "--log-file-name", "execution.log"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", help="config files or names (e.g. ope_epsilon_comparison)")
    parser.add_argument("--all", action="store_true", help="run every config in configs/")
    parser.add_argument("--output-root", default="output")
    args = parser.parse_args()

    configs = sorted(CONFIG_DIR.glob("*.yaml")) if args.all else [resolve_config(c) for c in args.configs]
    if not configs:
        parser.error("give at least one config or --all")
    output_root = Path(args.output_root)

    if len(configs) == 1:
        sys.exit(subprocess.call(command(configs[0], output_root)))

    # Several configs: run them in parallel, one thread each, logging stdout to files.
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    output_root.mkdir(parents=True, exist_ok=True)
    procs = []
    for cfg in configs:
        log = open(output_root / f"{cfg.stem}.stdout", "w")
        procs.append((cfg.stem, subprocess.Popen(command(cfg, output_root), stdout=log,
                                                 stderr=subprocess.STDOUT, env=env), log))
        print(f"started {cfg.stem}")
    failed = []
    for name, proc, log in procs:
        if proc.wait() != 0:
            failed.append(name)
        log.close()
        print(f"finished {name} (exit {proc.returncode})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
