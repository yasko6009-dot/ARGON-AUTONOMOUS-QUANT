# Reproducible research workflows

## Data boundaries and workload placement

- Keep live collection, paper execution, the SQLite market database, and
  persistent model state on the existing local host. The repository excludes
  the database, report history, active test manifest, model state, backups,
  and common secret files from Git.
- Use Codespaces for source changes and the synthetic mathematical regression
  suite. The Codespace has no live-data mount, credentials, or collector
  configuration; do not copy private market data into it.
- `.github/copilot-instructions.md` constrains Copilot to software development
  and protects active paper tests and validation gates.
- The Actions workflow targets a trusted, self-hosted runner labelled
  `argon-local`. It runs the synthetic tests and the existing read-only
  `engine.py --check` against the local dependencies and database. It is
  restricted to pushes to `main` and manual dispatch so untrusted pull
  requests cannot execute on the data-bearing runner. No GitHub-hosted runner
  minutes or artifacts are configured.
- The repository-scoped runner is installed under the ignored
  `.actions-runner/` directory and managed by
  `argon-edge-actions-runner.service`. Its registration credentials stay
  local. GitHub documents self-hosted Actions runners as free to use; the
  workflow does not start GitHub-hosted compute.
- The local systemd user service supervises the existing paper engine, restarts
  it only after regression checks pass, and waits for an active test to close
  before stopping it. Its ignored `research_memory.json` records cost
  attribution and failure diagnostics without symbols, raw data, or model
  parameters. It reports reproducible success only after two independent
  qualified forward tests.
- Mathematical research runs in the existing engine without LLMs or external
  inference APIs. Bounded expression trees evolve over feature terminals and
  addition, subtraction, multiplication, protected division, absolute value,
  signed-log and tanh operators; model fitting remains chronological ridge
  regression, and fitness uses the existing replay with recorded execution
  costs. Mutations are complexity-limited and evaluated on purged development
  windows before the existing independent forward-paper gates can promote a
  model. Persistent state and paper feedback stay local.
- A recency-weighted ridge candidate uses an exponential half-life tied to the
  training window, with all weights estimated from training timestamps only.
  Because labels are 300-second returns sampled every 15 seconds, training
  examples are also thinned to at least 301 seconds apart per instrument to
  reduce pseudo-replication. Chronological purges and independent paper
  qualification gates remain unchanged.
- The symbolic grammar is capped at four expressions per model, depth three,
  with six synthesized sets added to the existing 48-genome generation. This
  bounds each search pass to at most 216 thresholded policy evaluations;
  persistent generation seeds make the stochastic search reproducible.
  Commutative syntax and training-window behavior fingerprints remove duplicate
  formulas without examining development or paper outcomes. Time since the last
  paper-qualified model raises mutation and fresh-genome allocation while
  reducing parent reuse; it does not increase the candidate budget.
- Mature paper losses affect similar future candidates even with fewer than six
  trades, with the existing trade-count shrinkage and cost-stress accounting.
  Zero-trade tests receive no positive credit. Each completed paper window also
  replays the same model at the other fixed thresholds and independently checks
  each ledger; those counterfactuals inform later search only and cannot qualify
  or promote a model. Learning-rule sampling uses shrunk stressed outcomes with
  a 50% uniform exploration floor, so sparse paper evidence cannot starve a rule.
- NumPy vectorizes expression evaluation and linear algebra. C++ acceleration
  is intentionally not added until profiling identifies a safe, measurable
  bottleneck; it must not alter numerical or validation semantics.
- Azure is not provisioned by this repository. Consider it only for approved
  batch work on authorized public or sanitized inputs; leave live collection,
  private databases, and credentials local.

## Student benefits and cost controls

GitHub documents up to 180 Codespaces core-hours per month for verified
students; storage is subject to the account's plan allowance. A two-core
Codespace consumes core-hours while it is running, so stop it when idle and
check the account's current quota before starting it. The configuration is
only a template and does not create a Codespace.

Azure for Students currently advertises USD 100 in credit for eligible
students to use within 12 months, without a credit card at sign-up. Eligibility
is account-specific and includes age and full-time degree-study conditions.
Verify the offer and remaining credit in the Microsoft account before any
deployment. This project has not provisioned Azure resources or assumed that
the account is eligible. Azure credits are finite; do not attach a paid
subscription or run workloads beyond verified included credit.

No Codespace or Azure resource has been started: the account's current
Codespaces allowance could not be verified from the authenticated CLI, and no
Azure subscription or remaining-credit balance was verified. The supervisor
and engine make all runtime research and trading-model decisions through
deterministic mathematics; GitHub services remain optional development and
testing infrastructure.

## Local setup

Install `requirements-dev.txt`, then run:

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile engine.py program_evolution.py temporal_weighting.py independent_sampling.py
python3 engine.py --check
```

The last command requires the existing local ARGON dependencies and live
database, opens the database read-only, and does not start paper trading.

To install the local supervisor after reviewing the unit file:

```sh
systemctl --user link "$PWD/systemd/argon-edge-supervisor.service"
systemctl --user daemon-reload
systemctl --user enable --now argon-edge-supervisor.service
```

The service adopts an already-running engine instead of launching a duplicate.

## References

- [GitHub Education student benefits](https://docs.github.com/education/about-github-education/github-education-for-students/about-github-education-for-students)
- [GitHub Actions billing](https://docs.github.com/billing/concepts/product-billing/github-actions)
- [GitHub Codespaces billing](https://docs.github.com/billing/concepts/product-billing/github-codespaces)
- [Azure for Students offer details](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0170p/)
