"""Image self test (no GPU): writer switch reachable under tiering; tier module importable."""
import inspect, os
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.kv_offload.cpu import gpu_worker
src = inspect.getsource(TieringOffloadingSpec.create_worker)
assert "prefault_shard=self._replicated_prefault_shard" in src, "tiering create_worker not patched"
assert "prefault_shard" in inspect.signature(gpu_worker.CPUOffloadingWorker.__init__).parameters
f = gpu_worker._hkv_store_off
os.environ.pop("VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK", None)
assert [f((r, 4), object()) for r in range(4)] == [False] * 4, "default must be stock (all ranks store)"
os.environ["VLLM_KV_OFFLOAD_REPLICATED_WRITER_RANK"] = "0"
assert [f((r, 4), object()) for r in range(4)] == [False, True, True, True], "writer rank 0: ranks 1-3 must not store"
assert f(None, object()) is False and f((1, 4), None) is False, "private rows must always store"
import nvmekv, nvmekv.tier
print("tier selftest OK, nvmekv", nvmekv.__version__)
