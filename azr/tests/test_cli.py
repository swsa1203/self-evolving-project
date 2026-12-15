import pytest

from video_azr.cli import normalize_solver_cot_args


@pytest.mark.parametrize("args, expected", [
    ([], []),
    (["--solver-cot=True"], ["motion.solver_cot=true"]),
    (["--solver-cot=False"], ["motion.solver_cot=false"]),
    (["--solver-cot=false"], ["motion.solver_cot=false"]),
    (["--solver-cot=True", "trainer.total_training_steps=3"],
     ["trainer.total_training_steps=3", "motion.solver_cot=true"]),
    (["--solver-cot=True", "--cfg", "job"],
     ["--cfg", "job", "motion.solver_cot=true"]),
    (["motion.solver_cot=True"], ["motion.solver_cot=True"]),
])
def test_solver_cot_cli(args, expected):
    assert normalize_solver_cot_args(args) == expected


@pytest.mark.parametrize("args", [
    ["--solver-cot"], ["--solver-cot", "true"], ["--no-solver-cot"],
    ["--no-solver-cot=True"], ["--solver-cot="], ["--solver-cot=1"],
    ["--solver-cot=yes"], ["--solver-cot=maybe"],
    ["--solver-cot=True", "--solver-cot=False"],
    ["--solver-cot=True", "motion.solver_cot=False"],
    ["--solver-cot=False", "+motion.solver_cot=True"],
])
def test_solver_cot_cli_rejects_ambiguous_input(args):
    with pytest.raises(SystemExit):
        normalize_solver_cot_args(args)
