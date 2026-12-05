"""Compatibility shim — vendored code moved to ``autowsp.third_party``.

The vendored packages live inside the installed package so ``pip install``
ships them (Kaggle installs the source tree and runs ``kaggle/run_bench.py``
with only installed packages importable). The repo-root ``third_party/``
names are kept as import shims for in-repo callers/scripts.
"""
