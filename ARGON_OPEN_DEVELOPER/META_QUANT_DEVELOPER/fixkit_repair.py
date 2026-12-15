from pathlib import Path

from fixkit.repair.pygenprog import PyGenProg
from fixkit.localization.coverage import CoverageLocalization
from fixkit.genetic.transform import MutationTransformer
from fixkit.genetic.minimize import DefaultMutationMinimizer

root = Path.cwd()
subject = root/"subject"

repair = PyGenProg.from_source(
    src=subject,
    excludes=["tests.py"],
    localization=CoverageLocalization(
        subject,
        cov="policy",
        metric="Ochiai",
        tests=["tests.py"],
        out=root/"localization"
    ),
    population_size=40,
    max_generations=15,
    w_mut=0.3,
    workers=2,
    out=root/"evolution"
)

repair.minimizer = DefaultMutationMinimizer(
    fitness=repair.fitness
)

for i,candidate in enumerate(repair.repair()):
    if candidate.fitness >= 0.999999:
        dst = root/f"repair_{i:04d}"
        MutationTransformer().transform(candidate,dst)
        print("REPAIR_CANDIDATE:",dst,flush=True)
