import ast
import os
import sys
import time
import json
import random
import shutil
import hashlib
import traceback
import subprocess
from pathlib import Path

import core

from contract import (
    policy_source, extract_model,
    load_data, score, qualified
)

ROOT = Path.cwd()
OPEN = Path(os.environ["ARGON_OPEN_ROOT"])

MAGPY = OPEN/".venv-magpie/bin/python"
FIXPY = OPEN/".venv/bin/python"
MAGPIE = OPEN/"magpie/magpie"

FORWARD_WINDOW = 5400
rng = random.Random()


def save(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def log(event,**fields):
    record = {
        "time":time.time(),
        "event":event,
        **fields
    }

    with (ROOT/"HISTORY.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")

    print(json.dumps(record),flush=True)


def run(cmd,cwd,output,timeout):

    try:
        with output.open("w") as f:
            result = subprocess.run(
                list(map(str,cmd)),
                cwd=cwd,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=timeout
            )

        return result.returncode

    except subprocess.TimeoutExpired:
        return 124



def research_fitness(r):
    if r["trades"] == 0:
        return -1e15

    return r["stress"] - 10*max(0,20-r["trades"])


def magpie_search(job,meta):

    subject = job/"subject"
    subject.mkdir()

    parent = tuple(meta["model"])
    dimensions = len(meta["programs"])

    donors = []

    for _ in range(16):
        m = list(parent)

        m[rng.randrange(2)] = rng.randrange(dimensions)

        m[2] = rng.choice([-3,-2,-1,0,1,2,3])
        m[3] = rng.choice([-3,-2,-1,0,1,2,3])

        m[4] = rng.choice([5,10,20,30,50,75,100,150])

        donors.append(tuple(m))


    def compact(model):
        lines = policy_source(model).splitlines()
        return (
            lines[0] + " "
            + "; ".join(x.strip() for x in lines[1:])
        )

    text = "\n".join(
        compact(m) for m in [*donors,parent]
    ) + "\n"

    (subject/"policy.py").write_text(text)

    for name in ["fitness.py","contract.py","train.tsv"]:
        shutil.copy2(ROOT/name,subject/name)

    archive = job/"MAGPIE_CANDIDATES.jsonl"

    save(subject/"settings.json",{
        "dimensions":dimensions,
        "candidate_archive":str(archive)
    })

    scenario = job/"scenario.txt"

    scenario.write_text(
        "[software]\n"
        "path = subject\n"
        "target_files = policy.py\n"
        "fitness = output\n"
        f"run_cmd = {MAGPY} fitness.py\n"
        "run_timeout = 30\n\n"
        "[search]\n"
        "max_steps = 200\n"
        "max_time = 180\n"
        "possible_edits =\n"
        "    LineReplacement\n"
    )

    log("MAGPIE_SOURCE_EVOLUTION_STARTED")

    rc = run(
        [
            MAGPY,MAGPIE,
            "genetic_programming",
            "--scenario",scenario,
            "--seed",str(rng.randrange(1000000))
        ],
        job,
        job/"MAGPIE.log",
        240
    )

    if rc != 0:
        print("MAGPIE_ERROR_LOG:", flush=True)
        print(
            (job/"MAGPIE.log").read_text()[-6000:],
            flush=True
        )

    train = load_data(ROOT/"train.tsv")
    valid = load_data(ROOT/"validation.tsv")

    candidates = {parent:None}

    if archive.exists():
        for line in archive.read_text().splitlines():
            try:
                row = json.loads(line)

                model = extract_model(
                    row["source"],dimensions
                )

                candidates[model] = row["source"]

            except Exception:
                continue

    # Finansal seçim yalnızca sabit dış doğrulayıcı ile.
    parent_train = score(train,parent)
    parent_valid = score(valid,parent)

    ranked = sorted(
        candidates,
        key=lambda m: research_fitness(score(train,m)),
        reverse=True
    )

    selected = parent
    selected_train = parent_train
    selected_valid = parent_valid

    # En iyi eğitim adayı kalibrasyonda sınanır.
    if ranked:

        challenger = ranked[0]

        tr = score(train,challenger)
        va = score(valid,challenger)

        if (
            research_fitness(tr) > research_fitness(parent_train)
            and (
                not (
                    qualified(parent_train)
                    and qualified(parent_valid)
                )
                or (
                    qualified(tr)
                    and qualified(va)
                    and va["stress"] > parent_valid["stress"]
                )
            )
        ):
            selected = challenger
            selected_train = tr
            selected_valid = va

    if candidates[selected] is not None:
        (job/"MAGPIE_SELECTED_SOURCE.py").write_text(
            candidates[selected]
        )

    log(
        "MAGPIE_COMPLETE",
        exit_code=rc,
        unique_models=len(candidates),
        source_changed=selected != parent,
        parent_validation=parent_valid,
        selected_validation=selected_valid
    )

    return selected,selected_train,selected_valid


def safe_policy(code):

    tree = ast.parse(code)

    allowed = (
        ast.Module,ast.FunctionDef,ast.arguments,
        ast.arg,ast.Assign,ast.Return,ast.Name,
        ast.Load,ast.Store,ast.Constant,
        ast.BinOp,ast.UnaryOp,ast.USub,
        ast.UAdd,ast.Add,ast.Mult,
        ast.Subscript,ast.IfExp,ast.Compare,
        ast.GtE,ast.LtE
    )

    if not all(
        isinstance(node,allowed)
        for node in ast.walk(tree)
    ):
        return False

    if len(tree.body) != 1:
        return False

    fn = tree.body[0]

    return (
        isinstance(fn,ast.FunctionDef)
        and fn.name == "decide"
        and len(fn.body)==2
        and not fn.decorator_list
    )


def contract_tests(job,code,model,dimensions):

    subject = job/"repair"/"subject"
    subject.mkdir(parents=True,exist_ok=True)

    (subject/"policy.py").write_text(code)

    i,j,a,b,t = model

    tests = f'''
import random
from policy import decide

def expected(z):
    s = ({a})*z[{i}] + ({b})*z[{j}]
    return 1 if s >= {t} else (-1 if s <= -{t} else 0)

def test_regression():
    rng = random.Random(19837)
    for _ in range(256):
        z = [rng.randint(-100,100) for _ in range({dimensions})]
        assert decide(z) == expected(z)

def test_boundaries():
    for k in [-100,-1,0,1,100]:
        z = [k]*{dimensions}
        assert decide(z) == expected(z)
'''

    (subject/"tests.py").write_text(tests)

    rc = run(
        [FIXPY,"-m","pytest","-q","tests.py"],
        subject,
        job/"REGRESSION.log",
        60
    )

    return rc,subject


def prove_and_repair(job,model,dimensions):

    code = core.generate_policy(model)

    assert safe_policy(code)

    rc,subject = contract_tests(
        job,code,model,dimensions
    )

    if rc == 1:

        log("FIXKIT_REAL_REPAIR_STARTED")

        repairroot = subject.parent

        shutil.copy2(
            ROOT/"fixkit_repair.py",
            repairroot/"fixkit_repair.py"
        )

        # Fail closed if the isolated environment is unavailable.
        bwrap = shutil.which("bwrap")

        if not bwrap:
            raise RuntimeError("FIXKIT_SANDBOX_UNAVAILABLE")

        result = run(
            [
                bwrap,
                "--ro-bind","/","/",
                "--bind",repairroot,repairroot,
                "--dev","/dev",
                "--proc","/proc",
                "--tmpfs","/tmp",
                "--unshare-net",
                "--die-with-parent",
                "--chdir",repairroot,
                FIXPY,"fixkit_repair.py"
            ],
            repairroot,
            job/"FIXKIT.log",
            300
        )

        repaired = None

        for path in repairroot.glob("repair_*/policy.py"):
            try:
                candidate = path.read_text()

                if not safe_policy(candidate):
                    continue

                if not core.prove_policy(
                    candidate,model,dimensions
                ):
                    continue

                core.check_python(
                    candidate,model,dimensions
                )

                repaired = candidate
                break

            except Exception:
                continue

        if repaired is None:
            raise RuntimeError(
                f"FIXKIT_NO_VALID_REPAIR:{result}"
            )

        code = repaired

        log("FIXKIT_REPAIR_ACCEPTED")

    elif rc != 0:
        raise RuntimeError(f"TEST_ENVIRONMENT_ERROR:{rc}")

    else:
        log("FIXKIT_NOT_NEEDED_REGRESSION_PASS")

    assert safe_policy(code)
    assert core.prove_policy(code,model,dimensions)

    core.check_python(code,model,dimensions)

    (subject/"policy.py").write_text(code)

    with (subject/"tests.py").open("a") as f:
        f.write(f'''

from hypothesis import given, settings
from hypothesis import strategies as st

@settings(max_examples=2000, deadline=None)
@given(st.lists(
    st.integers(-100,100),
    min_size={dimensions},
    max_size={dimensions}
))
def test_generated_counterexamples(z):
    assert decide(z) == expected(z)
''')

    rc = run(
        [FIXPY,"-m","pytest","-q","tests.py"],
        subject,
        job/"HYPOTHESIS.log",
        120
    )

    if rc != 0:
        raise RuntimeError("INDEPENDENT_REGRESSION_FAILED")

    log("CVC5_AND_HYPOTHESIS_PASS")

    return code


def forward_gate(result):

    pf = result.get("stress_profit_factor")

    return (
        result["trades"] >= 30
        and result.get("markets",0) >= 3
        and result["base_net_usdt"] > 0
        and result["stress_net_usdt"] > 0
        and pf is not None
        and pf > 1.20
        and result.get("best_removed_stress_usdt",0)>0
    )


def main():

    while True:

        try:
            rows = core.read_labels()

            log("LIVE_LABELS",count=len(rows))

            if len(rows)<500:
                time.sleep(30)
                continue

            job = ROOT/"cycles"/str(time.time_ns())
            job.mkdir()

            generated = core.evolve(rows)

            if generated is None:
                log("JULIA_NO_MODEL")
                time.sleep(60)
                continue

            _,parent_meta,parent_code = generated

            model,tr,va = magpie_search(
                job,parent_meta
            )

            code = prove_and_repair(
                job,model,len(parent_meta["programs"])
            )

            metadata = dict(parent_meta)

            metadata.update({
                "model":model,
                "training":tr,
                "calibration":va,
                "calibration_pass":
                    qualified(tr) and qualified(va),
                "frozen_at":time.time(),
                "source_changed":
                    model != tuple(parent_meta["model"])
            })

            identity = hashlib.sha256(
                (code+json.dumps(metadata)).encode()
            ).hexdigest()[:20]

            dst = ROOT/"bank"/identity
            dst.mkdir()

            (dst/"policy.py").write_text(code)
            save(dst/"metadata.json",metadata)


            if not metadata["calibration_pass"]:

                status = {
                    "model":identity,
                    "stage":"CALIBRATION_REJECTED",
                    "training":tr,
                    "calibration":va,
                    "qualified":False,
                    "forward_started":False,
                    "real_orders":0
                }

                save(ROOT/"CURRENT_STATUS.json",status)
                save(dst/"rejected_result.json",status)

                log(
                    "CALIBRATION_REJECTED_CONTINUE_EVOLUTION",
                    result=va
                )

                time.sleep(30)
                continue

            start = metadata["frozen_at"]
            end = start+FORWARD_WINDOW

            observed = {}

            log(
                "FROZEN_FORWARD_STARTED",
                model=identity,
                calibration_pass=
                    metadata["calibration_pass"]
            )

            while True:

                for r in core.read_labels():

                    if start<=r["ts"]<end:
                        observed[
                            (r["symbol"],r["ts"])
                        ] = r

                fresh = sorted(
                    observed.values(),
                    key=lambda r:(r["ts"],r["symbol"])
                )

                metrics = core.forward_score(
                    fresh,metadata,code
                )

                parent = core.forward_score(
                    fresh,parent_meta,parent_code
                )

                complete = (
                    time.time() >= end+360
                )

                passed = (
                    complete
                    and metadata["calibration_pass"]
                    and forward_gate(metrics)
                    and (
                        not metadata["source_changed"]
                        or metrics["stress_net_usdt"]
                        > parent["stress_net_usdt"]
                    )
                )

                status = {
                    "model":identity,
                    "mode":"FRESH_LIVE_LABEL_SIMULATION",
                    "fresh_labels":len(fresh),
                    "completed":complete,
                    "elapsed_seconds":
                        int(time.time()-start),
                    "source_changed":
                        metadata["source_changed"],
                    "candidate":metrics,
                    "julia_parent":parent,
                    "qualified":passed,
                    "real_orders":0,
                    "production_modified":False
                }

                save(ROOT/"CURRENT_STATUS.json",status)
                save(dst/"forward_result.json",status)

                print(json.dumps(status),flush=True)

                if complete:

                    with (dst/"fresh_labels.jsonl").open("w") as f:
                        for r in fresh:
                            f.write(json.dumps(r)+"\n")

                    if passed:

                        save(ROOT/"LAST_QUALIFIED.json",{
                            "model":identity,
                            "path":str(dst),
                            "result":status
                        })

                        log(
                            "RESEARCH_MODEL_ACCEPTED",
                            model=identity
                        )

                    else:
                        log(
                            "MODEL_REJECTED",
                            model=identity,
                            result=metrics
                        )

                    break

                time.sleep(30)

        except KeyboardInterrupt:
            break

        except Exception:
            traceback.print_exc()
            time.sleep(60)


if __name__ == "__main__":
    main()
