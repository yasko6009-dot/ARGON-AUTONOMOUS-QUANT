import json
from pathlib import Path
from contract import extract_model, load_data, score

try:
    settings = json.loads(
        Path("settings.json").read_text()
    )

    source = Path("policy.py").read_text()

    model = extract_model(
        source,
        settings["dimensions"]
    )

    result = score(
        load_data("train.tsv"),
        model
    )

    objective = (
        1000000 - result["stress"]
        + 10*max(0,20-result["trades"])
        if result["trades"] > 0
        else 10000000
    )

    with open(settings["candidate_archive"],"a") as f:
        f.write(json.dumps({
            "model":model,
            "source":source,
            "training":result
        })+"\n")


except Exception as exc:
    objective = 100000000

    try:
        with open(
            settings["candidate_archive"]+".rejected",
            "a"
        ) as f:
            f.write(str(exc)+"\n")
    except Exception:
        pass

print("MAGPIE_FITNESS:",objective)
print("MAGPIE_OUTPUT:",objective)
