# Notebook Project Paths

## Found issues

- The notebook directory was moved from the repository root to `notebooks/`.
- Several notebooks use paths relative to the notebook kernel's current working directory.
- `src/` imports work only if the repository root is on `sys.path`.
- `data/...` and `results/...` resolve against the current working directory.
- `evaluation.ipynb` also uses `Path.home() / "newslens_evaluation"`, which is a user-specific output location.

## Required configuration

Every notebook should establish the project root at startup and add it to `sys.path`:

- Try the current working directory first.
- If it is the `notebooks/` directory, use its parent.
- Otherwise search parent directories for a directory containing `src/`.
- Set `PROJECT_ROOT`, `DATA_DIR`, `RESULTS_DIR`.
- Change the working directory to `PROJECT_ROOT` so existing `data/...` and `results/...` references remain valid.

This configuration uses no absolute, user-specific paths.

## Scope

The path configuration does not change evaluation parameters, model settings, generated metrics or historical V1/V2 review data. RAG and experiment logic should remain unchanged.

## Applied corrections

- A setup cell was added to all notebooks under `notebooks/`.
- The setup resolves `PROJECT_ROOT`, `DATA_DIR`, and `RESULTS_DIR` without user-specific absolute paths.
- `src/` is added to `sys.path` and the working directory is set to the repository root.
- Evaluation baselines and prompt-comparison outputs use `results/evaluation/` or `RESULTS_DIR`.
- No evaluation parameters or historical V1/V2 review data were changed.
