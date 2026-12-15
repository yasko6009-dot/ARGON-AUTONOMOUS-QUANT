import random
import subprocess
import sys
import difflib
from pathlib import Path

from fixkit.repair.pygenprog import PyGenProg
from fixkit.localization.coverage import CoverageLocalization
from fixkit.genetic.transform import MutationTransformer
from fixkit.genetic.minimize import DefaultMutationMinimizer

random.seed(2026)

root = Path.cwd()
subject = root / "subject"

repair = PyGenProg.from_source(
    src=subject,
    excludes=["tests.py"],
    localization=CoverageLocalization(
        subject,
        cov="recovery",
        metric="Ochiai",
        tests=["tests.py"],
        out=root / "localization"
    ),
    population_size=80,
    max_generations=25,
    w_mut=0.3,
    workers=4,
    out=root / "evolution"
)

repair.minimizer = DefaultMutationMinimizer(
    fitness=repair.fitness
)

original = (subject / "recovery.py").read_text()
tests = (subject / "tests.py").read_bytes()

candidates = repair.repair()
accepted = 0
seen = set()

for i, candidate in enumerate(candidates):

    if candidate.fitness < 0.999999:
        continue

    dst = root / f"candidate_{i:04d}"

    MutationTransformer().transform(candidate, dst)

    generated = (dst / "recovery.py").read_text()

    if generated == original or generated in seen:
        continue

    seen.add(generated)

    if (dst / "tests.py").read_bytes() != tests:
        continue

    check = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests.py"],
        cwd=dst,
        timeout=30
    )

    if check.returncode != 0:
        continue

    holdout = subprocess.run(
        [sys.executable, "-c", """
import re
from recovery import recover_layout_fragment

def norm(s):
    return re.sub(r"\\s+", "", s)

count = 0

for i in range(1000):
    cases = [
        f"a{i} <= b{i}",
        f"a{i} >= b{i}",
        f"= a{i}",
        f"a{i} + (",
        f"a{i} /",
    ]

    for source in cases:
        for candidate in recover_layout_fragment(source):
            assert norm(candidate) == norm(source)
        count += 1

    source = f"a{i} = b{i} + 2"

    assert any(
        norm(c) == norm(source)
        for c in recover_layout_fragment(source)
    )
    count += 1

print("HOLDOUT_CASES_PASSED:", count)
"""],
        cwd=dst,
        timeout=30
    )

    if holdout.returncode != 0:
        continue

    diff = "".join(difflib.unified_diff(
        original.splitlines(True),
        generated.splitlines(True),
        fromfile="original/recovery.py",
        tofile="candidate/recovery.py"
    ))

    (dst / "accepted.patch").write_text(diff)

    print("VERIFIED_PATCH:", dst, flush=True)
    print(diff, flush=True)

    accepted += 1

print("UNIQUE_VERIFIED_REPAIRS:", accepted)
print("PRODUCTION_PATCH_APPLIED: FALSE")
print("LLM_USED: FALSE")
