import os

# The tests use the embedding model that is already downloaded. Never wait on
# the network for it (a slow or offline connection made one test take 70 s).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
