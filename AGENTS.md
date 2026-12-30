# Package instructions

This is Mark Colley's standalone `embodied-human` package: a modular
simulated human with cited baselines, tasks and a benchmark. It uses
embodied-ui (devices, engines) and myosuite-carla (the MyoSuite full-body
driver) as optional dependencies; keep it importable without them.

- **Modules.** One module per category, registered by name. A module's
  defaults live in a `Parameters` dataclass whose `SOURCES` label each value
  as measured, standard, fitted, derived or assumed. Never invent a citation
  or a DOI; label unverified values as assumed.
- **References.** `bench/references.py` holds only aggregate published values
  with their source, conditions and acceptance range.
- **Honest interpretation.** Benchmarks that compare a module with the source
  of its own parameter are consistency checks; say so when reporting.
  Integrated benchmarks must run offline on myosuite-carla's vehicle
  surrogate and be seeded.
- **Licences.** Do not copy GPL code (User-in-the-Box, pyactr, arm_force_driving);
  reimplement from published equations.
- **Checks.**
  - Test: `python -m pytest tests -q`.
  - Lint: `python -m ruff check src tests`.
  - Types: `python -m mypy src/embodied_human --ignore-missing-imports`.
  - After changing defaults, regenerate `docs/parameters.md` with
    `python examples/parameter_table.py`, and rerun
    `python -m embodied_human.bench --out evidence/benchmark-baseline.json`.
  - After changing the attention, estimator or eye modules, refit the
    glance sampler with `python examples/calibrate_glances.py --out
    evidence/glance-calibration.json`. Report fitted and held-out results
    separately.
  - After changing the vestibular or response modules, rerun
    `examples/fit_motion_sickness.py` and `examples/fit_drt_load.py` and
    update the fitted constants they report.
- **CI.** `.github/workflows/tests.yml` runs the offline suite, ruff, mypy and the build on Python 3.11, 3.12 and 3.14; MyoSuite tests are skipped there. Musculoskeletal integrations require `myo-sim >= 0.3.0`. `.github/workflows/benchmarks.yml` compares the 21 protocol core profile on pull requests and main pushes. Its manual full profile runs all 28 protocols with the offline MyoSuite driver. Compare both code revisions with the same dependencies, profile and seed. Preserve known empirical failures and report new regressions, skips and changes to reference or validation declarations.
- **Records.** Record what was run, with versions, in VALIDATION.md.
- Keep commit authorship with the human owner. Do not add AI co-author
  trailers.

<!-- agent-standards:defects:start -->
## Report and fix defects that you encounter

Prepare a fix for every defect that you encounter while working in this repository, including defects outside the current task. Keep each fix on its own branch.

1. Reproduce the defect with a minimal example: the input, the command, the versions, the observed result, and the expected result.
2. Search the open and closed issues and pull requests. Use the existing issue if there is one.
3. Otherwise, create an issue first. Include the reproducible example.
4. Then create a pull request that links the issue. Include the reproducible example as a test that fails without the fix. If the repository has no tests, give the commands and both results in the description. This section is the maintainer's request for such pull requests.

Do the same for a defect in an upstream package that you encounter while using this repository, if the policy of that project allows contributions from agents. Read its contribution guidelines first, follow its process, and respect its limits. If the policy does not allow them or does not mention them, give the reproducible example and the proposed fix to the person you work for.

Report security vulnerabilities privately. Keep participant data and content from private repositories out of public issues and pull requests.
<!-- agent-standards:defects:end -->
