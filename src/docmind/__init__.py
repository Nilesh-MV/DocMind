"""DocMind package initialization and macOS OpenMP safety defaults."""

import os

# Prevent macOS OpenMP crashes (exit code 139) when both PyTorch and faiss-cpu
# load their bundled libomp runtimes in the same process. Must run before any
# submodule imports torch or faiss.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
