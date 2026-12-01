# Notebook Workflow Rules (`loan_approval_model.ipynb`)

- **Never edit `.ipynb` JSON directly** unless explicitly asked.
- Always edit the Jupytext-paired percent-format `.py` file (`loan_approval_model.py`).
  - If `loan_approval_model.py` does not exist yet, run `.\nb.bat pair` first.
- Before inspecting `.ipynb` outputs or debugging large logs, run `.\nb.bat clean` if needed to avoid bloated JSON.
- After editing `loan_approval_model.py`:
  1. Syntax-check it: `python -m py_compile loan_approval_model.py`.
  2. Run `.\nb.bat sync` automatically to sync edits to `loan_approval_model.ipynb`.
  3. When execution or verification is needed, run `.\nb.bat run` automatically (syncs and executes the notebook in-place).
- Always invoke `.\nb.bat` non-interactively with a CLI argument (`clean`, `pair`, `sync`, `run`, `html`, `py`).
