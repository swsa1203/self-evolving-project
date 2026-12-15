"""Translate --solver-cot=True/False to the existing Hydra configuration."""
from __future__ import annotations

import argparse


def normalize_solver_cot_args(args: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    value = None
    remaining = []
    for arg in args:
        if arg == "--solver-cot" or arg.startswith("--no-solver-cot"):
            parser.error("use --solver-cot=True or --solver-cot=False")
        if arg.startswith("--solver-cot="):
            if value is not None:
                parser.error("--solver-cot must be specified only once")
            value = arg.split("=", 1)[1].lower()
            if value not in ("true", "false"):
                parser.error("--solver-cot expects True or False")
        else:
            remaining.append(arg)
    if value is not None:
        if any(a.lstrip("+~").split("=", 1)[0] == "motion.solver_cot"
               for a in remaining):
            parser.error("do not mix --solver-cot with motion.solver_cot")
        remaining.append(f"motion.solver_cot={value}")
    return remaining
