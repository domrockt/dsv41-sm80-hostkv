"""Writer subprocess for kill -9 / unclean-epoch tests (host buffers only)."""
import hashlib, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
from nvmekv.safe_blockfile import SafeBlockStore
logging.getLogger("nvmekv").setLevel(logging.CRITICAL)


def path_for(root, seed, i):
    h = hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=32).hexdigest()
    return f"{root}/m_abc_r0/{h[:3]}/{h[3:5]}_g{i % 3}/{h}.bin"


def data_for(seed, i, size):
    blk = random.Random(seed * 1000003 + i).randbytes(4096)  # cheap, i-dependent
    return (blk * (size // 4096 + 1))[:size]


if __name__ == "__main__":
    root, seed, size, count, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    st = SafeBlockStore(root, expect_volume_id="vol-test", weights_fp=None, image_id=None)
    assert st.enabled, st.disabled_reason
    i = 0
    while count < 0 or i < count:
        d = data_for(seed, i, size)
        half = size // 2
        st.write_file(path_for(root, seed, i), [(0, half), (half, size - half)],
                      lambda k, v, d=d: v.__setitem__(slice(None), d[(0 if k == 0 else half):(half if k == 0 else size)]))
        i += 1
    if mode == "clean":
        st.clean_shutdown()
    elif mode == "exit":
        os._exit(0)
