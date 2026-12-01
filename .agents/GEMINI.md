# Notebook Workflow Rules (`loan_approval_model.ipynb`)

- **Never edit `.ipynb` JSON directly** unless explicitly asked.
- Always edit the paired percent-format script (`loan_approval_model.py`).
  - If `loan_approval_model.py` does not exist yet, run `.\nb.bat pair` first.
- Before inspecting `.ipynb` outputs or debugging large logs, run `.\nb.bat clean` if needed to avoid bloated JSON.
- After editing `loan_approval_model.py`:
  1. Run `python -m py_compile loan_approval_model.py` to catch syntax errors fast.
  2. Run `.\nb.bat sync` to update `loan_approval_model.ipynb`.
  3. When execution/verification is needed, run `.\nb.bat run` (which syncs and executes the notebook in-place).
- Keep `nb.bat` non-interactive when passing CLI arguments (`clean`, `pair`, `sync`, `run`, `html`, `py`).