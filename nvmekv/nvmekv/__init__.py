"""nvmekv: hardened NVMe/filesystem KV-offload backend for vLLM (FSOffloadingSpec).

Importing this package has no side effects and imports neither torch nor vllm;
only safe_fs_backend / safe_fs_spec need them.
"""

__version__ = "0.1.6+fast1"
