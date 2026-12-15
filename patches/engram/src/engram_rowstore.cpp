// engram_rowstore.cpp - Engram row reader for DeepSeek-V4.1 CPU-only SHM tables
// (VLLM_DSV41_ENGRAM_SHM_DIR + VLLM_DSV41_ENGRAM_SHM_REGISTER=0, shard files on NVMe).
//
// ers_lookup_host() has the cudaHostFn_t signature void(*)(void*). It is enqueued with
// cudaLaunchHostFunc / cuLaunchHostFunc on the Engram prefetch stream, so it becomes a host
// node of the CUDA graph and also runs eagerly. It makes NO CUDA and NO Python calls,
// allocates nothing per call and never throws.
//
// I/O errors (review 2026-12-01): transient errors (EINTR, EAGAIN, EIO, ENOMEM, EBUSY, ENOBUFS,
// ETIMEDOUT, short read) are retried with a short backoff (VLLM_DSV41_ENGRAM_HOSTFUNC_IO_RETRIES,
// default 4). A persistent failure zero-fills that output row (weight AND scale row, so it dequantizes
// to exact zeros), records a sticky per-store error (first errno/path/offset/id, plus a counter) and
// returns normally. Python polls it with ers_error() outside the graph and fails the engine with a
// readable message. Only ERS_ABORT_ON_IO_ERROR restores the old abort().
//
// Attribution:
//  * Thread pool + host-function structure adapted from zebgop dsv41reap-pp
//    overlay/engram_ssd/row_store.cpp and engram_ssd.py (Apache-2.0), which in turn credit
//    0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000 adapter/row_store.cpp (MIT, (c) 2026 0xSero).
//  * "Copy page-cache hits with preadv2(RWF_NOWAIT) first, then POSIX_FADV_WILLNEED all misses,
//    then read them" and POSIX_FADV_RANDOM on the weight files come from GNmac-lab
//    patches/patch_row_store_overlap.py (MIT).
//  See NOTICE.
//
// Layout (prepare-engram-shm.py): per layer and shard a weight file [rows, row_bytes] (FP8) and a
// scale file [rows, scale_bytes] (UE8M0), both starting at byte 0, dense, padded to 4 KiB.
// Output row r in [0, T*part): tok = r / part, lh = r % part; lh >= valid_heads or an id outside
// [vocab_start, vocab_end) (incl. -1 padding / DEAD_ID) gives an all-zero weight and scale row,
// byte-identical to engram_cpu_gather.cpp.
//
// Lookahead prefetch (VLLM_DSV41_ENGRAM_LOOKAHEAD, engram_lookahead.py): ers_la_* are optional, advisory
// entry points that request the weight pages of future lookups; they never touch the staging buffers or
// the lookup's locks, and the lookup path itself is unchanged.
//
// Build (see build.sh): g++ -O2 -g -Wall -Wextra -std=c++17 -D_GNU_SOURCE -shared -fPIC -pthread
//                       engram_rowstore.cpp -o _dsv41_engram_rowstore.so

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

#define ERS_ABI 2

enum : uint32_t {
  ERS_NOWAIT = 1u,
  ERS_FADV_RANDOM = 2u,
  ERS_SCALES_MMAP = 4u,
  ERS_SCALES_RAM = 8u,
  ERS_ZERO = 16u,
  ERS_SCALES_PREFETCH = 32u,
  ERS_ABORT_ON_IO_ERROR = 64u,  // old behaviour: abort() on a persistent I/O error
  ERS_LOCK_SCALES = 128u,       // mlock() the resident scale copy (SCALES_RAM / SCALES_MMAP)
};

namespace ers_impl {

constexpr int kMaxBatch = 256;      // rows per fetch_range call (bounds the on-stack miss arrays)
constexpr int kTraceCap = 4096;     // ring entries
constexpr uint64_t kPage = 4096;
constexpr uint64_t kAdviseChunk = 2ull << 20;  // fadvise/madvise WILLNEED is capped per call by the kernel
constexpr int kNumStats = 15;
// lookahead prefetch (VLLM_DSV41_ENGRAM_LOOKAHEAD), see the block before the end of this namespace
constexpr int kLaVersion = 2;
constexpr int kLaNumStats = 5;
constexpr int kLaIdsBatch = 1024;   // row ids per batch = between two cancel/close checks
constexpr int kLaMaxRowPages = 4;   // 4 KiB pages one row may touch (row_bytes <= 3 * 4096)
// Process-wide cancel flag of the prefetcher: constant-initialised and trivially destructible, so a
// detached prefetch call may still read it while the process exits.
static std::atomic<int32_t> g_la_cancel{0};

uint64_t now_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

void set_err(char *err, int32_t errlen, const char *fmt, ...) {
  if (!err || errlen <= 0) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(err, size_t(errlen), fmt, ap);
  va_end(ap);
}

long env_long(const char *name, long dflt, long lo, long hi) {
  const char *v = std::getenv(name);
  if (!v || !*v) return dflt;
  char *end = nullptr;
  long x = std::strtol(v, &end, 10);
  if (end == v) return dflt;
  return std::max(lo, std::min(hi, x));
}

struct Segment {
  std::string w_path, s_path;
  int64_t g_start = 0, g_end = 0, file_row_off = 0;
  int w_fd = -1, s_fd = -1;
  // SCALES_MMAP: mapping of the segment's scale rows; s_base points at file row file_row_off.
  void *s_map = nullptr;
  size_t s_map_len = 0;
  const uint8_t *s_base = nullptr;
  // SCALES_RAM: anonymous copy of the segment's scale rows.
  uint8_t *s_ram = nullptr;
  size_t s_ram_len = 0;
  bool s_ram_locked = false;
};

struct Store;

struct Job {
  Store *store = nullptr;
  const int32_t *ids = nullptr;
  uint8_t *w = nullptr;
  uint8_t *s = nullptr;
  int64_t n = 0;        // output rows
  int64_t chunk = 1;    // rows per chunk
  int64_t nchunks = 0;
};

void run_chunks(const Job &job, std::atomic<int64_t> &next);

// Persistent pool. The caller also takes chunks. run() is not reentrant (Store::call_mu).
struct Pool {
  std::vector<std::thread> threads;
  std::mutex m;
  std::condition_variable cv_work, cv_idle;
  Job job;
  uint64_t gen = 0;
  int active = 0;
  bool stop = false;
  std::atomic<int64_t> next{0};

  explicit Pool(int n) {
    try {
      for (int i = 0; i < n; ++i) threads.emplace_back([this] { loop(); });
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~Pool() { shutdown(); }
  void shutdown() {
    {
      std::lock_guard<std::mutex> g(m);
      stop = true;
    }
    cv_work.notify_all();
    for (auto &t : threads)
      if (t.joinable()) t.join();
    threads.clear();
  }
  void loop() {
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lk(m);
    for (;;) {
      cv_work.wait(lk, [&] { return stop || gen != seen; });
      if (stop) return;
      seen = gen;
      Job local = job;  // copied under the lock; stays valid while we are counted in `active`
      ++active;
      lk.unlock();
      run_chunks(local, next);
      lk.lock();
      if (--active == 0) cv_idle.notify_all();
    }
  }
  void run(const Job &j) {
    {
      std::unique_lock<std::mutex> lk(m);
      // A worker that joined the previous job late may still be leaving it.
      cv_idle.wait(lk, [&] { return active == 0; });
      job = j;
      next.store(0, std::memory_order_relaxed);
      ++gen;
    }
    if (!threads.empty()) cv_work.notify_all();
    run_chunks(j, next);
    std::unique_lock<std::mutex> lk(m);
    // All chunks are claimed; wait until every worker that claimed one has finished it.
    cv_idle.wait(lk, [&] { return active == 0; });
  }
};

struct Store {
  int32_t row_bytes = 0, scale_bytes = 0, valid_heads = 0, part_heads = 0;
  int64_t vocab_start = 0, vocab_end = 0;
  uint32_t flags = 0;
  int scale_mode = 0;  // 0 pread, 1 mmap, 2 ram
  int64_t inline_rows = 24, chunk_rows = 16;
  int io_retries = 4;
  bool finalized = false;
  std::vector<Segment> segs;
  Pool *pool = nullptr;
  std::mutex call_mu;
  std::atomic<bool> nowait{true};
  std::atomic<bool> nowait_logged{false};
  // stats
  std::atomic<uint64_t> lookups{0}, rows_total{0}, rows_zero{0}, w_hits{0}, w_misses{0}, s_misses{0},
      ns_total{0}, ns_max{0}, pool_calls{0}, inline_calls{0}, nowait_disabled{0}, max_rows{0},
      io_errors{0}, io_retries_done{0}, scale_locked_bytes{0};
  // lookahead prefetch: calls, row ids seen, pages requested, ns spent, calls cut short by cancel/close
  std::atomic<uint64_t> pf_calls{0}, pf_rows{0}, pf_pages{0}, pf_ns{0}, pf_cut{0};
  std::atomic<int32_t> pf_inflight{0};  // prefetch calls inside this store right now (ers_close waits for 0)
  std::atomic<bool> closing{false};     // set by ers_close: prefetch calls return at their next check
  // sticky first I/O error (message written once, under err_mu)
  std::mutex err_mu;
  std::atomic<bool> err_set{false};
  char err_msg[512] = {0};
  // trace ring (t0_ns, t1_ns, rows, misses)
  std::mutex trace_mu;
  uint64_t trace[kTraceCap][4];
  uint64_t trace_n = 0;
};

void sleep_us(long us) {
  struct timespec ts{us / 1000000, (us % 1000000) * 1000};
  while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
  }
}

bool transient_errno(int e) {
  return e == EAGAIN || e == EIO || e == ENOMEM || e == EBUSY || e == ENOBUFS || e == ETIMEDOUT;
}

// Persistent I/O failure: remember the first one, count all, log the first few. Never throws.
void record_io_error(Store *s, const char *what, const char *path, uint64_t off, int64_t id, int err) {
  const uint64_t n = s->io_errors.fetch_add(1, std::memory_order_relaxed) + 1;
  if (!s->err_set.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> g(s->err_mu);
    if (!s->err_set.load(std::memory_order_relaxed)) {
      std::snprintf(s->err_msg, sizeof(s->err_msg), "%s file=%s off=%llu id=%lld errno=%d (%s)", what,
                    path ? path : "?", (unsigned long long)off, (long long)id, err, std::strerror(err));
      s->err_set.store(true, std::memory_order_release);
    }
  }
  if (n <= 8)
    std::fprintf(stderr, "engram rowstore I/O ERROR #%llu: %s file=%s off=%llu id=%lld errno=%d (%s); row served as zeros\n",
                 (unsigned long long)n, what, path ? path : "?", (unsigned long long)off, (long long)id, err,
                 std::strerror(err));
  if (s->flags & ERS_ABORT_ON_IO_ERROR) {
    std::fprintf(stderr, "engram rowstore FATAL: aborting (VLLM_DSV41_ENGRAM_HOSTFUNC_ABORT_ON_IO_ERROR=1)\n");
    std::fflush(stderr);
    std::abort();
  }
}

// true = all bytes read. Retries transient errors and short reads with a short backoff.
bool pread_all(Store *s, int fd, uint8_t *dst, size_t len, uint64_t off, const char *path, int64_t id) {
  int tries = 0;
  while (len) {
    ssize_t got = pread(fd, dst, len, off_t(off));
    if (got > 0) {
      dst += got;
      len -= size_t(got);
      off += uint64_t(got);
      continue;
    }
    const int e = got < 0 ? errno : EIO;  // got == 0: EOF (file truncated or replaced underneath us)
    if (got < 0 && e == EINTR) continue;
    if ((got == 0 || transient_errno(e)) && tries < s->io_retries) {
      s->io_retries_done.fetch_add(1, std::memory_order_relaxed);
      sleep_us(200L << tries);  // 0.2, 0.4, 0.8, 1.6 ms ...
      ++tries;
      continue;
    }
    record_io_error(s, got == 0 ? "short read (EOF)" : "pread failed", path, off, id, e);
    return false;
  }
  return true;
}

// true = fully copied from page cache; false = miss (the miss pass reads it, with retries/error handling).
bool read_cached(Store *s, int fd, uint8_t *dst, size_t len, uint64_t off) {
  if (!(s->flags & ERS_NOWAIT) || !s->nowait.load(std::memory_order_relaxed)) return false;
  struct iovec v{dst, len};
  for (;;) {
    ssize_t got = preadv2(fd, &v, 1, off_t(off), RWF_NOWAIT);
    if (got == ssize_t(len)) return true;
    if (got >= 0) return false;  // partially cached: re-read fully in the miss pass
    int e = errno;
    if (e == EINTR) continue;
    if (e == EOPNOTSUPP || e == ENOSYS || e == EINVAL) {
      s->nowait.store(false, std::memory_order_relaxed);
      s->nowait_disabled.store(1, std::memory_order_relaxed);
      if (!s->nowait_logged.exchange(true))
        std::fprintf(stderr, "engram rowstore: preadv2(RWF_NOWAIT) unsupported (errno=%d), using plain pread\n", e);
    }
    return false;  // EAGAIN (not cached) or any other error: the blocking pread decides
  }
}

struct Miss {
  int fd;
  uint8_t *dst;
  uint32_t len;
  uint64_t off;
  int64_t id;
  const char *path;
  uint8_t *zw, *zs;  // the output row's weight and scale bytes: zeroed together on a persistent error
};

inline const Segment *find_seg(const Store *s, int64_t id) {
  const size_t n = s->segs.size();
  if (n == 1) return &s->segs[0];
  size_t lo = 0, hi = n;  // segments are sorted and contiguous
  while (hi - lo > 1) {
    size_t mid = (lo + hi) / 2;
    if (s->segs[mid].g_start <= id) lo = mid; else hi = mid;
  }
  return &s->segs[lo];
}

void update_max(std::atomic<uint64_t> &a, uint64_t v) {
  uint64_t cur = a.load(std::memory_order_relaxed);
  while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
  }
}

// Output rows [lo, hi), hi - lo <= kMaxBatch.
void fetch_range(Store *s, const int32_t *ids, uint8_t *wout, uint8_t *sout, int64_t lo, int64_t hi) {
  const int64_t part = s->part_heads, valid = s->valid_heads;
  const size_t rb = size_t(s->row_bytes), sb = size_t(s->scale_bytes);
  Miss miss[2 * kMaxBatch];
  int nm = 0;
  // SCALES_MMAP / SCALES_RAM: copies are deferred until the weight misses' WILLNEED is out, so a scale
  // page that is (unexpectedly) not resident never delays the start of the weight reads.
  const uint8_t *sc_src[kMaxBatch];
  uint8_t *sc_dst[kMaxBatch];
  int nsc = 0;
  uint64_t zero = 0, whit = 0, wmiss = 0, smiss = 0;
  for (int64_t r = lo; r < hi; ++r) {
    uint8_t *dw = wout + r * int64_t(rb);
    uint8_t *ds = sout + r * int64_t(sb);
    const int64_t tok = r / part, lh = r % part;
    int64_t id = -1;
    if (lh < valid) id = int64_t(ids[tok * valid + lh]);
    if (lh >= valid || id < s->vocab_start || id >= s->vocab_end || (s->flags & ERS_ZERO)) {
      std::memset(dw, 0, rb);
      std::memset(ds, 0, sb);
      ++zero;
      continue;
    }
    const Segment *g = find_seg(s, id);
    const int64_t local = id - g->g_start + g->file_row_off;
    const uint64_t woff = uint64_t(local) * rb;
    if (read_cached(s, g->w_fd, dw, rb, woff)) {
      ++whit;
    } else {
      miss[nm++] = Miss{g->w_fd, dw, uint32_t(rb), woff, id, g->w_path.c_str(), dw, ds};
      ++wmiss;
    }
    const int64_t srow = id - g->g_start;  // row within the segment's scale range
    if (s->scale_mode == 1) {
      sc_src[nsc] = g->s_base + srow * int64_t(sb);
      sc_dst[nsc++] = ds;
    } else if (s->scale_mode == 2) {
      sc_src[nsc] = g->s_ram + srow * int64_t(sb);
      sc_dst[nsc++] = ds;
    } else {
      const uint64_t soff = uint64_t(local) * sb;
      if (!read_cached(s, g->s_fd, ds, sb, soff)) {
        miss[nm++] = Miss{g->s_fd, ds, uint32_t(sb), soff, id, g->s_path.c_str(), dw, ds};
        ++smiss;
      }
    }
  }
  int order[2 * kMaxBatch];
  if (nm) {
    // Start the reads of all missing pages together, then wait for them one by one.
    for (int k = 0; k < nm; ++k) order[k] = k;
    std::sort(order, order + nm, [&](int a, int b) {
      if (miss[a].fd != miss[b].fd) return miss[a].fd < miss[b].fd;
      return miss[a].off < miss[b].off;
    });
    int last_fd = -1;
    uint64_t last_page = ~0ull;
    for (int k = 0; k < nm; ++k) {
      const Miss &m = miss[order[k]];
      const uint64_t p0 = m.off / kPage, p1 = (m.off + m.len - 1) / kPage;
      for (uint64_t p = p0; p <= p1; ++p) {
        if (m.fd == last_fd && p == last_page) continue;
        posix_fadvise(m.fd, off_t(p * kPage), off_t(kPage), POSIX_FADV_WILLNEED);
        last_fd = m.fd;
        last_page = p;
      }
    }
  }
  for (int k = 0; k < nsc; ++k) std::memcpy(sc_dst[k], sc_src[k], sb);
  int failed[2 * kMaxBatch];
  int nf = 0;
  for (int k = 0; k < nm; ++k) {
    const Miss &m = miss[order[k]];
    if (!pread_all(s, m.fd, m.dst, m.len, m.off, m.path, m.id)) failed[nf++] = order[k];
  }
  // Never serve a half-read row: zero weight AND scale (a zero scale byte dequantizes to 0). Done after
  // all reads, so a successful read of the row's other half cannot overwrite the zeros.
  for (int k = 0; k < nf; ++k) {
    std::memset(miss[failed[k]].zw, 0, rb);
    std::memset(miss[failed[k]].zs, 0, sb);
  }
  s->rows_zero.fetch_add(zero, std::memory_order_relaxed);
  s->w_hits.fetch_add(whit, std::memory_order_relaxed);
  s->w_misses.fetch_add(wmiss, std::memory_order_relaxed);
  s->s_misses.fetch_add(smiss, std::memory_order_relaxed);
}

void fetch_span(Store *s, const int32_t *ids, uint8_t *w, uint8_t *sc, int64_t lo, int64_t hi) {
  for (int64_t a = lo; a < hi; a += kMaxBatch) fetch_range(s, ids, w, sc, a, std::min<int64_t>(hi, a + kMaxBatch));
}

void run_chunks(const Job &job, std::atomic<int64_t> &next) {
  for (;;) {
    const int64_t c = next.fetch_add(1, std::memory_order_relaxed);
    if (c >= job.nchunks) return;
    const int64_t lo = c * job.chunk, hi = std::min<int64_t>(job.n, lo + job.chunk);
    fetch_span(job.store, job.ids, job.w, job.s, lo, hi);
  }
}

void do_lookup(Store *s, const int32_t *ids, int64_t T, uint8_t *w, uint8_t *sc) {
  if (!s || T <= 0) return;
  const uint64_t t0 = now_ns();
  std::lock_guard<std::mutex> g(s->call_mu);
  const uint64_t miss0 = s->w_misses.load(std::memory_order_relaxed) + s->s_misses.load(std::memory_order_relaxed);
  const int64_t n = T * int64_t(s->part_heads);
  if (n <= s->inline_rows || !s->pool) {
    fetch_span(s, ids, w, sc, 0, n);
    s->inline_calls.fetch_add(1, std::memory_order_relaxed);
  } else {
    Job j;
    j.store = s;
    j.ids = ids;
    j.w = w;
    j.s = sc;
    j.n = n;
    j.chunk = s->chunk_rows;
    j.nchunks = (n + j.chunk - 1) / j.chunk;
    s->pool->run(j);
    s->pool_calls.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t t1 = now_ns(), dt = t1 - t0;
  const uint64_t misses =
      s->w_misses.load(std::memory_order_relaxed) + s->s_misses.load(std::memory_order_relaxed) - miss0;
  s->lookups.fetch_add(1, std::memory_order_relaxed);
  s->rows_total.fetch_add(uint64_t(n), std::memory_order_relaxed);
  s->ns_total.fetch_add(dt, std::memory_order_relaxed);
  update_max(s->ns_max, dt);
  update_max(s->max_rows, uint64_t(n));
  {
    std::lock_guard<std::mutex> tg(s->trace_mu);
    uint64_t *e = s->trace[s->trace_n % kTraceCap];
    e[0] = t0;
    e[1] = t1;
    e[2] = uint64_t(n);
    e[3] = misses;
    ++s->trace_n;
  }
}

// ---- lookahead prefetch (VLLM_DSV41_ENGRAM_LOOKAHEAD) -------------------------------------------------
// Engram row ids are a pure function of the prompt's token ids, so the rows of the NEXT prefill chunks can
// be requested from the page cache while the GPUs compute the current one. Everything here is advisory:
// it never touches the staging buffers, takes no lock of the lookup path, and a wrong, late or missing
// prefetch costs time, never correctness (the lookup reads whatever is missing itself).

// CPU twin of engram._hash_ids_kernel (immutable after ers_la_hasher_new; shared by all stores of a rank).
struct LaHasher {
  int32_t num_layers = 0, max_ngram = 0, num_heads = 0, cols = 0;  // cols = (max_ngram - 1) * num_heads
  int64_t pad_id = 0;       // compressed id used for blocked n-gram slots
  int64_t dead_token = -1;  // prompt token id that breaks n-grams (image sentinel); -1 = none
  std::vector<int32_t> token_map;      // token id -> compressed id
  std::vector<int64_t> mult;           // [layers, max_ngram]
  std::vector<int64_t> prime, offset;  // [layers, cols]
};

// Row ids of n consecutive positions; tok points at the first one and `back` tokens of the same request
// precede it in memory (a lookback beyond them is "before position 0" and blocks the n-gram, like
// `lookback < 0` in the kernel). out: [n, ncols] = hash columns [col0, col0 + ncols) of `layer`.
// Kernel semantics: once a slot is blocked (before position 0, or a dead token) every longer n-gram of that
// position hashes pad_id; rolling ^= value * multiplier (int64, cannot overflow: the multipliers are bounded
// by compute_hash_multipliers); id = rolling % prime + offset.
void la_hash(const LaHasher *h, const int32_t *tok, int64_t back, int64_t n, int32_t layer, int32_t col0,
             int32_t ncols, int32_t *out) {
  const int G = h->max_ngram, H = h->num_heads;
  const int64_t *mult = h->mult.data() + size_t(layer) * size_t(G);
  const int64_t *prime = h->prime.data() + size_t(layer) * size_t(h->cols);
  const int64_t *offset = h->offset.data() + size_t(layer) * size_t(h->cols);
  const int32_t *map = h->token_map.data();
  const int64_t nmap = int64_t(h->token_map.size());
  const int c_lo = col0, c_hi = col0 + ncols;
  for (int64_t i = 0; i < n; ++i) {
    int32_t *o = out + i * ncols;
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < G; ++shift) {
      int64_t value = h->pad_id;
      if (!blocked) {
        if (i - shift < -back) {
          blocked = true;
        } else {
          const int64_t t = int64_t(tok[i - shift]);
          if (t == h->dead_token) {
            blocked = true;
          } else {
            value = int64_t(map[t < 0 ? 0 : (t >= nmap ? nmap - 1 : t)]);
          }
        }
      }
      rolling ^= uint64_t(value) * uint64_t(mult[shift]);
      if (shift > 0) {
        const int c0 = std::max((shift - 1) * H, c_lo), c1 = std::min(shift * H, c_hi);
        for (int c = c0; c < c1; ++c) {
          int64_t m = int64_t(rolling) % prime[c];
          if (m < 0) m += prime[c];  // not reached with the real multipliers (rolling stays non-negative)
          o[c - c_lo] = int32_t(m + offset[c]);
        }
      }
    }
  }
}

struct LaPage {
  int fd;
  uint64_t page;
};

// One prefetch call inside a store. seq_cst on both sides (here and in ers_close): either this call sees
// `closing` and leaves without touching the store, or ers_close sees it in flight and waits. (The Python
// owner additionally serialises calls and close with a lock, so a call never starts on a freed store.)
struct LaCall {
  Store *s;
  bool ok;
  explicit LaCall(Store *st) : s(st), ok(false) {
    s->pf_inflight.fetch_add(1);
    ok = !s->closing.load();
  }
  ~LaCall() { s->pf_inflight.fetch_sub(1); }
};

inline bool la_stop(const Store *s) {
  return s->closing.load(std::memory_order_relaxed) || g_la_cancel.load(std::memory_order_relaxed) != 0;
}

// Requests the weight pages of `count` (<= kLaIdsBatch) row ids; ids outside [vocab_start, vocab_end)
// (other ranks' rows) are skipped exactly like the lookup skips them. Returns the distinct pages requested.
//   mode 0: posix_fadvise(WILLNEED) per 4 KiB page (asynchronous: returns once the reads are submitted)
//   mode 1: readahead(2) per page (same kernel path as mode 0)
//   mode 2: blocking pread of each page into a scratch buffer (synchronous)
uint64_t la_request_pages(const Store *s, const int32_t *ids, int64_t count, int32_t mode, uint8_t *scratch) {
  LaPage pg[kLaIdsBatch * kLaMaxRowPages];  // count <= kLaIdsBatch, <= kLaMaxRowPages pages per row (la_store_ok)
  const uint64_t rb = uint64_t(s->row_bytes);
  int m = 0;
  for (int64_t r = 0; r < count; ++r) {
    const int64_t id = int64_t(ids[r]);
    if (id < s->vocab_start || id >= s->vocab_end) continue;
    const Segment *g = find_seg(s, id);
    const uint64_t off = uint64_t(id - g->g_start + g->file_row_off) * rb;
    for (uint64_t p = off / kPage, p1 = (off + rb - 1) / kPage; p <= p1; ++p) pg[m++] = LaPage{g->w_fd, p};
  }
  std::sort(pg, pg + m,
            [](const LaPage &x, const LaPage &y) { return x.fd != y.fd ? x.fd < y.fd : x.page < y.page; });
  uint64_t pages = 0;
  for (int k = 0; k < m; ++k) {
    if (k && pg[k].fd == pg[k - 1].fd && pg[k].page == pg[k - 1].page) continue;
    const off_t o = off_t(pg[k].page * kPage);
    if (mode == 0) {
      posix_fadvise(pg[k].fd, o, off_t(kPage), POSIX_FADV_WILLNEED);
    } else if (mode == 1) {
      readahead(pg[k].fd, o, size_t(kPage));
    } else {
      ssize_t got;
      do got = pread(pg[k].fd, scratch, size_t(kPage), o);
      while (got < 0 && errno == EINTR);  // errors are ignored here: the real lookup reports them
    }
    ++pages;
  }
  return pages;
}

inline bool la_store_ok(const Store *s) {
  return s && s->finalized && s->row_bytes > 0 && s->row_bytes <= (kLaMaxRowPages - 1) * int32_t(kPage);
}

}  // namespace ers_impl

using namespace ers_impl;

extern "C" {

typedef struct ers_work {
  Store *store;
  const int32_t *ids;
  uint8_t *w_out;
  uint8_t *s_out;
  int64_t num_tokens;
} ers_work;

static_assert(sizeof(ers_work) == 40, "ers_work ABI (ctypes mirror in engram_hostfunc.py)");

int32_t ers_abi_version(void) { return ERS_ABI; }
int32_t ers_work_size(void) { return int32_t(sizeof(ers_work)); }

Store *ers_open(int32_t row_bytes, int32_t scale_bytes, int32_t valid_heads, int32_t part_heads,
                int64_t vocab_start, int64_t vocab_end, int32_t nthreads, uint32_t flags, char *err,
                int32_t errlen) {
  if (row_bytes <= 0 || scale_bytes <= 0 || part_heads <= 0 || valid_heads <= 0 || valid_heads > part_heads ||
      vocab_end <= vocab_start || vocab_start < 0) {
    set_err(err, errlen, "ers_open: bad geometry row_bytes=%d scale_bytes=%d valid=%d part=%d vocab=[%lld,%lld)",
            row_bytes, scale_bytes, valid_heads, part_heads, (long long)vocab_start, (long long)vocab_end);
    return nullptr;
  }
  if ((flags & ERS_SCALES_MMAP) && (flags & ERS_SCALES_RAM)) {
    set_err(err, errlen, "ers_open: SCALES_MMAP and SCALES_RAM are exclusive");
    return nullptr;
  }
  Store *s = new (std::nothrow) Store;
  if (!s) {
    set_err(err, errlen, "ers_open: out of memory");
    return nullptr;
  }
  s->row_bytes = row_bytes;
  s->scale_bytes = scale_bytes;
  s->valid_heads = valid_heads;
  s->part_heads = part_heads;
  s->vocab_start = vocab_start;
  s->vocab_end = vocab_end;
  s->flags = flags;
  s->scale_mode = (flags & ERS_SCALES_MMAP) ? 1 : (flags & ERS_SCALES_RAM) ? 2 : 0;
  s->inline_rows = env_long("VLLM_DSV41_ENGRAM_HOSTFUNC_INLINE_ROWS", 24, 0, 1L << 40);
  s->chunk_rows = env_long("VLLM_DSV41_ENGRAM_HOSTFUNC_CHUNK_ROWS", 16, 1, 1L << 20);
  s->io_retries = int(env_long("VLLM_DSV41_ENGRAM_HOSTFUNC_IO_RETRIES", 4, 0, 12));
  if (nthreads < 0) nthreads = 0;
  if (nthreads > 256) nthreads = 256;
  try {
    if (nthreads > 0) s->pool = new Pool(nthreads);
  } catch (...) {
    set_err(err, errlen, "ers_open: cannot start %d threads", nthreads);
    delete s;
    return nullptr;
  }
  return s;
}

int32_t ers_add_segment(Store *s, const char *w_path, const char *s_path, int64_t g_start, int64_t g_end,
                        int64_t file_row_off, char *err, int32_t errlen) {
  if (!s || s->finalized) {
    set_err(err, errlen, "ers_add_segment: store missing or already finalized");
    return -1;
  }
  if (!w_path || !s_path || g_end <= g_start || file_row_off < 0) {
    set_err(err, errlen, "ers_add_segment: bad segment [%lld,%lld) off=%lld", (long long)g_start,
            (long long)g_end, (long long)file_row_off);
    return -1;
  }
  Segment g;
  g.w_path = w_path;
  g.s_path = s_path;
  g.g_start = g_start;
  g.g_end = g_end;
  g.file_row_off = file_row_off;
  const int64_t rows_end = file_row_off + (g_end - g_start);
  g.w_fd = open(w_path, O_RDONLY | O_CLOEXEC);
  if (g.w_fd < 0) {
    set_err(err, errlen, "open(%s) failed: %s", w_path, std::strerror(errno));
    return -1;
  }
  g.s_fd = open(s_path, O_RDONLY | O_CLOEXEC);
  if (g.s_fd < 0) {
    set_err(err, errlen, "open(%s) failed: %s", s_path, std::strerror(errno));
    close(g.w_fd);
    return -1;
  }
  struct stat st;
  if (fstat(g.w_fd, &st) != 0 || uint64_t(st.st_size) < uint64_t(rows_end) * uint64_t(s->row_bytes)) {
    set_err(err, errlen, "weight file %s too small: %lld < %lld", w_path, (long long)st.st_size,
            (long long)(rows_end * s->row_bytes));
    close(g.w_fd);
    close(g.s_fd);
    return -1;
  }
  if (fstat(g.s_fd, &st) != 0 || uint64_t(st.st_size) < uint64_t(rows_end) * uint64_t(s->scale_bytes)) {
    set_err(err, errlen, "scale file %s too small: %lld < %lld", s_path, (long long)st.st_size,
            (long long)(rows_end * s->scale_bytes));
    close(g.w_fd);
    close(g.s_fd);
    return -1;
  }
  s->segs.push_back(std::move(g));
  return 0;
}

int32_t ers_finalize(Store *s, char *err, int32_t errlen) {
  if (!s || s->finalized) {
    set_err(err, errlen, "ers_finalize: store missing or already finalized");
    return -1;
  }
  std::sort(s->segs.begin(), s->segs.end(),
            [](const Segment &a, const Segment &b) { return a.g_start < b.g_start; });
  if (s->segs.empty() || s->segs.front().g_start != s->vocab_start || s->segs.back().g_end != s->vocab_end) {
    set_err(err, errlen, "ers_finalize: segments do not cover [%lld,%lld)", (long long)s->vocab_start,
            (long long)s->vocab_end);
    return -1;
  }
  for (size_t i = 1; i < s->segs.size(); ++i) {
    if (s->segs[i].g_start != s->segs[i - 1].g_end) {
      set_err(err, errlen, "ers_finalize: gap/overlap at row %lld", (long long)s->segs[i].g_start);
      return -1;
    }
  }
  const uint64_t sb = uint64_t(s->scale_bytes);
  for (auto &g : s->segs) {
    const uint64_t rows = uint64_t(g.g_end - g.g_start);
    const uint64_t s_off = uint64_t(g.file_row_off) * sb, s_len = rows * sb;
    if (s->flags & ERS_FADV_RANDOM) posix_fadvise(g.w_fd, 0, 0, POSIX_FADV_RANDOM);
    if (s->scale_mode == 1) {
      const uint64_t map_off = (s_off / kPage) * kPage;
      const uint64_t pad = s_off - map_off;
      const size_t len = size_t(pad + s_len);
      void *p = mmap(nullptr, len, PROT_READ, MAP_SHARED, g.s_fd, off_t(map_off));
      if (p == MAP_FAILED) {
        set_err(err, errlen, "mmap(%s) failed: %s", g.s_path.c_str(), std::strerror(errno));
        return -1;
      }
      g.s_map = p;
      g.s_map_len = len;
      g.s_base = static_cast<const uint8_t *>(p) + pad;
      // Make the scales really resident. madvise/fadvise(WILLNEED) is capped per call by the kernel
      // (force_page_cache_ra: max(io_pages, ra_pages)), so one whole-range WILLNEED left most of the
      // ~0.72 GiB cold (review 2026-12-01). MADV_POPULATE_READ (Linux >= 5.14) faults everything in
      // synchronously; on older kernels fall back to chunked WILLNEED + touching every page.
      int prc = madvise(p, len, MADV_POPULATE_READ);
      for (int k = 0; prc != 0 && (errno == EINTR || errno == EAGAIN) && k < 8; ++k)
        prc = madvise(p, len, MADV_POPULATE_READ);  // already-populated pages are cheap to revisit
      if (prc != 0) {
        const int e = errno;
        if (e != EINVAL && e != ENOSYS) {
          set_err(err, errlen, "MADV_POPULATE_READ(%s) failed: %s", g.s_path.c_str(), std::strerror(e));
          return -1;  // EIO/EFAULT: the file cannot be read now, better fail at start-up than SIGBUS later
        }
        for (uint64_t o = 0; o < len; o += kAdviseChunk)
          madvise(static_cast<uint8_t *>(p) + o, size_t(std::min<uint64_t>(kAdviseChunk, len - o)), MADV_WILLNEED);
        volatile uint8_t sink = 0;
        for (uint64_t o = 0; o < len; o += kPage) sink = sink + static_cast<const volatile uint8_t *>(p)[o];
        (void)sink;
      }
      madvise(p, len, MADV_RANDOM);  // if pages are evicted after all: no readahead around a 8-byte row
      if ((s->flags & ERS_LOCK_SCALES) && mlock(p, len) == 0) {
        s->scale_locked_bytes.fetch_add(len, std::memory_order_relaxed);
      } else if (s->flags & ERS_LOCK_SCALES) {
        std::fprintf(stderr, "engram rowstore: mlock(%s scales, %zu bytes) failed: %s (pages stay evictable)\n",
                     g.s_path.c_str(), len, std::strerror(errno));
      }
    } else if (s->scale_mode == 2) {
      g.s_ram = static_cast<uint8_t *>(std::malloc(size_t(s_len)));
      if (!g.s_ram) {
        set_err(err, errlen, "malloc(%llu) for scales failed", (unsigned long long)s_len);
        return -1;
      }
      g.s_ram_len = size_t(s_len);
      uint64_t done = 0;
      while (done < s_len) {
        ssize_t got = pread(g.s_fd, g.s_ram + done, size_t(std::min<uint64_t>(s_len - done, 64ull << 20)),
                            off_t(s_off + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
          set_err(err, errlen, "reading scales %s failed: %s", g.s_path.c_str(),
                  got == 0 ? "EOF" : std::strerror(errno));
          return -1;
        }
        done += uint64_t(got);
      }
      // The anonymous copy is authoritative: drop the page-cache duplicate of this range.
      posix_fadvise(g.s_fd, off_t(s_off), off_t(s_len), POSIX_FADV_DONTNEED);
      if ((s->flags & ERS_LOCK_SCALES) && mlock(g.s_ram, g.s_ram_len) == 0) {
        g.s_ram_locked = true;
        s->scale_locked_bytes.fetch_add(g.s_ram_len, std::memory_order_relaxed);
      } else if (s->flags & ERS_LOCK_SCALES) {
        std::fprintf(stderr, "engram rowstore: mlock(%s scale copy, %zu bytes) failed: %s (may be swapped)\n",
                     g.s_path.c_str(), g.s_ram_len, std::strerror(errno));
      }
    } else if (s->flags & ERS_SCALES_PREFETCH) {
      for (uint64_t o = 0; o < s_len; o += kAdviseChunk)
        posix_fadvise(g.s_fd, off_t(s_off + o), off_t(std::min<uint64_t>(kAdviseChunk, s_len - o)),
                      POSIX_FADV_WILLNEED);
    }
  }
  s->finalized = true;
  return 0;
}

void ers_lookup_host(void *work) {
  const ers_work *wk = static_cast<const ers_work *>(work);
  if (!wk || !wk->store) return;
  do_lookup(wk->store, wk->ids, wk->num_tokens, wk->w_out, wk->s_out);
}

int32_t ers_lookup_sync(Store *s, const int32_t *ids, int64_t T, uint8_t *w_out, uint8_t *s_out) {
  if (!s || !s->finalized) return -1;
  do_lookup(s, ids, T, w_out, s_out);
  return 0;
}

void ers_stats(Store *s, uint64_t *out, int32_t n) {
  if (!s || !out) return;
  const uint64_t v[kNumStats] = {
      s->lookups.load(std::memory_order_relaxed),     s->rows_total.load(std::memory_order_relaxed),
      s->rows_zero.load(std::memory_order_relaxed),   s->w_hits.load(std::memory_order_relaxed),
      s->w_misses.load(std::memory_order_relaxed),    s->s_misses.load(std::memory_order_relaxed),
      s->ns_total.load(std::memory_order_relaxed),    s->ns_max.load(std::memory_order_relaxed),
      s->pool_calls.load(std::memory_order_relaxed),  s->inline_calls.load(std::memory_order_relaxed),
      s->nowait_disabled.load(std::memory_order_relaxed), s->max_rows.load(std::memory_order_relaxed),
      s->io_errors.load(std::memory_order_relaxed),   s->io_retries_done.load(std::memory_order_relaxed),
      s->scale_locked_bytes.load(std::memory_order_relaxed),
  };
  for (int32_t i = 0; i < n && i < kNumStats; ++i) out[i] = v[i];
}

int32_t ers_num_stats(void) { return kNumStats; }

// Persistent I/O errors since open (saturated at INT32_MAX); copies the first error's text into msg.
int32_t ers_error(Store *s, char *msg, int32_t len) {
  if (!s) return 0;
  const uint64_t n = s->io_errors.load(std::memory_order_relaxed);
  if (n && msg && len > 0 && s->err_set.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> g(s->err_mu);
    std::snprintf(msg, size_t(len), "%s", s->err_msg);
  }
  return n > uint64_t(INT32_MAX) ? INT32_MAX : int32_t(n);
}

// Copies up to max_events most recent trace entries (oldest first), 4 u64 each. Returns the count.
int32_t ers_trace(Store *s, uint64_t *out, int32_t max_events) {
  if (!s || !out || max_events <= 0) return 0;
  std::lock_guard<std::mutex> tg(s->trace_mu);
  const uint64_t have = std::min<uint64_t>(s->trace_n, kTraceCap);
  const uint64_t k = std::min<uint64_t>(have, uint64_t(max_events));
  const uint64_t first = s->trace_n - k;
  for (uint64_t i = 0; i < k; ++i) {
    const uint64_t *e = s->trace[(first + i) % kTraceCap];
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = e[j];
  }
  return int32_t(k);
}

// ---- lookahead prefetch API (optional symbols; ERS_ABI is unchanged) -----------------------------------

int32_t ers_la_version(void) { return kLaVersion; }
int32_t ers_la_num_stats(void) { return kLaNumStats; }

// token_map [map_len] int32; multipliers [num_layers, max_ngram], primes and offsets
// [num_layers, (max_ngram-1)*num_heads] int64 (NgramHashState buffers). nullptr on bad arguments.
LaHasher *ers_la_hasher_new(const int32_t *token_map, int64_t map_len, int64_t pad_id, int64_t dead_token,
                            int32_t num_layers, int32_t max_ngram, int32_t num_heads,
                            const int64_t *multipliers, const int64_t *primes, const int64_t *offsets) {
  if (!token_map || map_len <= 0 || !multipliers || !primes || !offsets || num_layers <= 0 || num_layers > 4096 ||
      max_ngram < 2 || max_ngram > 64 || num_heads <= 0 || num_heads > kLaIdsBatch || pad_id < 0)
    return nullptr;
  const int64_t cols = int64_t(max_ngram - 1) * num_heads;
  if (cols > kLaIdsBatch) return nullptr;
  for (int64_t i = 0; i < int64_t(num_layers) * cols; ++i)
    if (primes[i] <= 0) return nullptr;
  for (int64_t i = 0; i < map_len; ++i)
    if (token_map[i] < 0) return nullptr;
  LaHasher *h = nullptr;
  try {
    h = new LaHasher;
    h->num_layers = num_layers;
    h->max_ngram = max_ngram;
    h->num_heads = num_heads;
    h->cols = int32_t(cols);
    h->pad_id = pad_id;
    h->dead_token = dead_token;
    h->token_map.assign(token_map, token_map + map_len);
    h->mult.assign(multipliers, multipliers + int64_t(num_layers) * max_ngram);
    h->prime.assign(primes, primes + int64_t(num_layers) * cols);
    h->offset.assign(offsets, offsets + int64_t(num_layers) * cols);
  } catch (...) {
    delete h;
    return nullptr;
  }
  return h;
}

void ers_la_hasher_free(LaHasher *h) { delete h; }

static bool la_args_ok(const LaHasher *h, const int32_t *tokens, int64_t n_ctx, int64_t n, int32_t layer,
                       int32_t col0, int32_t ncols) {
  return h && tokens && n_ctx >= 0 && n >= 0 && layer >= 0 && layer < h->num_layers && col0 >= 0 && ncols > 0 &&
         ncols <= kLaIdsBatch && col0 <= h->cols - ncols;
}

// Row ids only (tests, validation): tokens holds n_ctx lookback tokens followed by the n wanted positions
// (n_ctx < max_ngram-1 means the request starts there). out: int32 [n, ncols]. 0 on success, -1 on bad args.
int32_t ers_la_hash(const LaHasher *h, const int32_t *tokens, int64_t n_ctx, int64_t n, int32_t layer,
                    int32_t col0, int32_t ncols, int32_t *out) {
  if (!la_args_ok(h, tokens, n_ctx, n, layer, col0, ncols) || !out) return -1;
  la_hash(h, tokens + n_ctx, n_ctx, n, layer, col0, ncols, out);
  return 0;
}

// Hashes n positions (token layout as in ers_la_hash) and requests the weight pages of their rows in
// store s. col0/ncols are the store's own hash columns (ncols must equal its valid_heads). mode: see
// la_request_pages. Any thread, never under the GIL (the caller is a ctypes CDLL call). Returns the pages
// requested (0 when the store is closing or the prefetcher is cancelled), -1 on bad arguments.
int64_t ers_la_prefetch_tokens(Store *s, const LaHasher *h, const int32_t *tokens, int64_t n_ctx, int64_t n,
                               int32_t layer, int32_t col0, int32_t ncols, int32_t mode) {
  if (!la_store_ok(s) || !la_args_ok(h, tokens, n_ctx, n, layer, col0, ncols) || ncols != s->valid_heads ||
      mode < 0 || mode > 2)
    return -1;
  LaCall call(s);
  if (!call.ok) return 0;
  const uint64_t t0 = now_ns();
  int32_t ids[kLaIdsBatch];
  uint8_t scratch[kPage];
  const int64_t step = std::max<int64_t>(1, kLaIdsBatch / ncols);  // tokens per batch
  int64_t done = 0;
  uint64_t pages = 0;
  bool cut = false;
  for (int64_t a = 0; a < n; a += step) {
    if (la_stop(s)) {
      cut = true;
      break;
    }
    const int64_t b = std::min<int64_t>(n, a + step);
    la_hash(h, tokens + n_ctx + a, n_ctx + a, b - a, layer, col0, ncols, ids);
    pages += la_request_pages(s, ids, (b - a) * ncols, mode, scratch);
    done = b;
  }
  s->pf_calls.fetch_add(1, std::memory_order_relaxed);
  s->pf_rows.fetch_add(uint64_t(done) * uint64_t(ncols), std::memory_order_relaxed);
  s->pf_pages.fetch_add(pages, std::memory_order_relaxed);
  s->pf_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  if (cut) s->pf_cut.fetch_add(1, std::memory_order_relaxed);
  return int64_t(pages);
}

// out[0..4] = calls, rows, pages, ns, cut (cumulative); fills min(n, ers_la_num_stats()) values.
void ers_la_stats(Store *s, uint64_t *out, int32_t n) {
  if (!s || !out) return;
  const uint64_t v[kLaNumStats] = {
      s->pf_calls.load(std::memory_order_relaxed), s->pf_rows.load(std::memory_order_relaxed),
      s->pf_pages.load(std::memory_order_relaxed), s->pf_ns.load(std::memory_order_relaxed),
      s->pf_cut.load(std::memory_order_relaxed)};
  for (int32_t i = 0; i < n && i < kLaNumStats; ++i) out[i] = v[i];
}

// Process-wide: on != 0 makes every running and future prefetch call return at its next check.
void ers_la_cancel(int32_t on) { g_la_cancel.store(on ? 1 : 0); }

void ers_close(Store *s) {
  if (!s) return;
  // Lookahead prefetch calls leave at their next check; never free the store under one (LaCall).
  // Without lookahead pf_inflight is always 0 and this is a no-op.
  s->closing.store(true);
  for (int i = 0; s->pf_inflight.load() > 0; ++i) {
    if (i >= 10000) {  // ~2 s: a prefetch read is stuck in the kernel -> leak the store instead
      std::fprintf(stderr, "engram_rowstore: ers_close: a lookahead prefetch call is still running; "
                           "store %p is leaked, not freed\n", static_cast<void *>(s));
      return;
    }
    sleep_us(200);
  }
  {
    std::lock_guard<std::mutex> g(s->call_mu);  // never close under a running lookup
  }
  delete s->pool;
  s->pool = nullptr;
  for (auto &g : s->segs) {
    if (g.s_map) munmap(g.s_map, g.s_map_len);  // also drops an mlock
    if (g.s_ram_locked) munlock(g.s_ram, g.s_ram_len);
    std::free(g.s_ram);
    if (g.w_fd >= 0) close(g.w_fd);
    if (g.s_fd >= 0) close(g.s_fd);
  }
  delete s;
}

}  // extern "C"
