import os

# The golden files were produced single-threaded; keep BLAS/torch deterministic.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
