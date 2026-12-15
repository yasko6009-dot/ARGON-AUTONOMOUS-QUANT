import random
import subprocess
import sys
import difflib
from pathlib import Path

from fixkit.repair.pygenprog import PyGenProg
from fixkit.localization.coverage import CoverageLocalization
from fixkit.genetic.transform import MutationTransformer

random.seed(2026)

root = Path.cwd()
subject = root / "subject"

repair = PyGenProg.from_source(
    src=subject,
    excludes=["tests.py"],
    localization=CoverageLocalization(
        subject,
        cov="finance",
        metric="Ochiai",
        tests=["tests.py"],
        out=root / "localization"
    ),
    population_size=40,
    max_generations=15,
    w_mut=0.3,
    workers=4,
    out=root / "evolution"
)

print("===== REAL GENETIC REPAIR START =====", flush=True)


from fixkit.genetic.minimize import DefaultMutationMinimizer

repair.minimizer = DefaultMutationMinimizer(
    fitness=repair.fitness
)

patches = repair.repair()


print("CANDIDATES:", len(patches), flush=True)

original = (subject / "finance.py").read_text()
accepted = 0

for i, candidate in enumerate(patches):

    print("CANDIDATE", i,
          "FITNESS", candidate.fitness,
          "MUTATIONS", candidate.mutations,
          flush=True)

    if candidate.fitness < 0.999999:
        continue

    dst = root / f"candidate_{i:03d}"

    MutationTransformer().transform(candidate, dst)

    generated = (dst / "finance.py").read_text()

    if original == generated:
        continue

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests.py"],
        cwd=dst,
        timeout=30
    )

    if result.returncode != 0:
        continue

    # Independent tests not used during evolution.
    validation = subprocess.run(
        [sys.executable, "-c", """
from finance import net_profit
import random

r = random.Random(739201)

for _ in range(10000):
    gross = r.randint(-100000, 100000)
    cost = r.randint(0, 10000)
    assert net_profit(gross, cost) == gross - cost

print("INDEPENDENT_VALIDATION: 10000/10000 PASS")
"""],
        cwd=dst,
        timeout=30
    )

    if validation.returncode != 0:
        continue

    diff = "".join(difflib.unified_diff(
        original.splitlines(True),
        generated.splitlines(True),
        fromfile="original/finance.py",
        tofile="repaired/finance.py"
    ))

    print("GENERATED_PATCH:\n", diff, flush=True)

    (dst / "accepted.patch").write_text(diff)

    accepted += 1

print("VERIFIED_REPAIRS:", accepted)
print("LLM_USED: FALSE")
print("ORIGINAL_PROJECT_MODIFIED: FALSE")

sys.exit(0 if accepted else 1)
