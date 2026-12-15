# Guide for AI assistants

This page is for language models and coding agents that read this repository for someone. It explains what was built, why, and how
to find out which parts are useful on **another** system. People can read it too; it is a compact map of the project.

**Your task is not to copy this setup.** It was built for one model on one kind of machine. Check the user's system first, then
recommend only the parts that solve a problem the user really has. "Nothing here helps you" is a valid result.

## The project in one minute

| | |
|---|---|
| Goal | serve DeepSeek-V4.1-Flash to about 20 coding agents at once, each with a long context |
| Machine | 4 SM80 GPUs with 80 GB each, all behind **one** PCIe 4.0 x16 uplink, 123 GiB RAM, desktop CPU, NVMe |
| Main limit | GPU memory: the weights take about 72.5 of 80 GiB per GPU, so little is left for KV data |
| Workload | agent turns: long shared or growing prefixes, few new tokens per turn, short pauses, many returning sessions |

Each part answers one problem. If the user does not have the problem, they do not need the part.

| Problem | Answer here | Where |
|---|---|---|
| More live context than fits on the GPUs | KV records in host RAM, the most recent ones also on the GPUs | `patches/host-kv-pool/` |
| Returning sessions are computed again | RAM tier, NVMe tier behind it | `patches/tier/`, `nvmekv/` |
| A cache file could be damaged or belong to other weights | checksums, namespaces and epochs; every doubt is a cache miss | `nvmekv/` |
| 189 GiB of lookup tables do not fit into RAM next to everything else | read rows from NVMe inside the CUDA graph, with read-ahead | `patches/engram/` |
| GPUs wait for each other over a slow shared link during prefill | split the MoE step into two half batches | `patches/prefill-comm/` |
| One long prompt slows down everyone who is generating | run prefill only in every fourth step | `PREFILL_SCHEDULE_INTERVAL` |

**Keep two things apart that are easy to mix up.** The *host KV pool* extends the **live** context, meaning requests that run right
now. The *RAM and NVMe tiers* keep **idle** sessions. More RAM makes the RAM tier larger, not the live context.

## Step 1: look at the user's system

These commands only read. Ask the user for what you cannot run.

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max --format=csv
nvidia-smi topo -m            # how the GPUs are connected
nvidia-smi topo -p2p r        # does GPU peer-to-peer work?
free -g; df -h /dev/shm       # RAM and shared memory
lsblk -d -o NAME,SIZE,ROTA,MODEL
```

Then find out:

1. Which model and which inference engine, in which version?
2. How many requests run at the same time, and how long are the contexts (median and maximum)?
3. How much of each prompt is already cached? vLLM reports prefix-cache hits in its metrics.
4. What hurts today: time to first token, decode speed, preemptions, out-of-memory errors, or slow returning sessions?
5. Is the machine in production? Who notices when it stops?

## Step 2: what applies?

| The user has | What can be used |
|---|---|
| DeepSeek-V4.1-Flash, 4x SM80 GPUs with 80 GB, working peer-to-peer | the whole repository; this is the tested case |
| The same model, other GPU count or size | untested. The launcher warns. Check first that the weights fit at all |
| The same model on newer GPUs | these patches target the SM80 code path of the base image. Look for upstream support first |
| Another model with vLLM | **not** the patches. `nvmekv` is the most portable part, but it was only tested with this model and this vLLM version. The ideas below may help |
| Another engine (SGLang, llama.cpp, ...) | no code from here, only the ideas |
| Contexts that fit into GPU memory and no returning sessions | probably nothing. Say so |

Reasons to stop and tell the user:

- The vLLM files differ from `patches/base.sha256`. The patches replace exact text and are not meant to be forced onto other versions.
- GPU peer-to-peer does not work.
- `/dev/shm` or the RAM is too small for the chosen tiers.
- The user needs tested behaviour on other hardware, or a record of long uptimes. Neither exists here.

## Step 3: ideas that carry over

Questions to think through for the user's own system. The numbers come from this machine, and some were measured with development
builds. Use them to see which effects are worth measuring, not as a forecast.

**Memory**

- *Which part of the KV data grows, and who really needs it?* Here about four fifths of it is identical on all GPUs and is read only
  for selected rows. That is the reason why host RAM works. With ordinary full attention every step reads all KV data, and the same
  design would be limited by PCIe. Check this before you suggest host offload for another model.
- *Is the problem live context or idle sessions?* A tier behind the GPU helps with idle sessions. When the **running** requests did
  not fit, the tier alone reached about 70 % of normal speed with 5.7 s to the first token. The pool reached 98.5 % and 0.7 s.
- *Sizing.* Here a token takes 896 bytes in the RAM tier, so 1 GiB holds about 1.2M tokens. The resident region takes 720 bytes per
  token on every GPU. Calculate these values again for any other model.

**Speed**

- *Keep the normal case on the original code path.* The first pool cost 4.5 % with a single stream although nothing was moved out. The
  cause was the more general read path, not the copy to RAM. It disappeared when fully resident batches used the original path again.
- *Look at where prefix hits end.* Hits in steps of 512 instead of 128 tokens meant about 200 more computed tokens per agent turn and
  2.7 % fewer turns per hour. For short agent turns this matters more than it seems.
- *RAM in front of NVMe.* In an over-capacity test the RAM tier raised throughput from 4292 to 5791 turns per hour compared with NVMe
  alone, and it wrote far less to the drive.
- *Count the writers.* With tensor parallelism every rank may store the same block. One writer was enough here and saved three
  quarters of that traffic.
- *Who competes for the RAM?* A larger RAM tier leaves less page cache. If the model reads tables from disk, cold prompts get slower.

**Safety**

- *A cache must be allowed to fail.* Every check that fails leads to recomputing, never to an error or to wrong data.
- *What identifies a cache block?* Weights, block format and image belong in the key. After any of them changes, old blocks must not
  match.
- *What is left after a crash?* Shared memory in `/dev/shm` survives a killed process. Here that was 48 GiB, too much
  for a second copy to fit at the next start. Test a hard kill, not only a clean stop.

**Measuring**

- *Compare like with like.* A version without tiers looked better than it was, because the reference paid for its tiers.
- *Compare cold with cold.* What looked like a loss of quality was a difference in where the cached prefix ended. Two unchanged runs
  also differ from each other; measure that noise first.
- *Test the bad moments:* more load than fits, many sessions at once after a restart, a killed process, a full disk.

## Step 4: advise, then change

Prefer small steps that can be undone. A sensible order:

1. Measure the current state with the user's own workload, or as described in
   [docs/reproducing.md](docs/reproducing.md).
2. Try settings that need no patch, such as the prefill interval, if the user's vLLM version has it.
3. Add one part at a time and measure again. `HOST_KV=0`, `RAM_TIER_GIB=0` and an empty `KV_STORE_DIR` turn parts off.
4. Keep the old configuration, and test the way back **before** it is needed.

`scripts/launch.sh dry-run` prints the checks and the full command without starting anything. Use it first and show the user the
result.

**Ask the user before you**

- stop or restart a running engine,
- write the Engram tables (about 190 GiB) or prepare an NVMe store,
- start the container: it runs privileged, with host network, host IPC and host PID namespace,
- make the API reachable from other machines,
- delete cache files or files in `/dev/shm`.

## Facts to pass on correctly

- 3.78M live tokens are guaranteed, 7.9M are the engine's best case, 5.74M are the largest load that was tested.
- Decoding gets slower when the context exceeds the resident region: 1501 instead of 2043 tok/s with 20 streams (-27 %), of which
  the long context itself is a part.
- The 0.7 s to the first token belong to the 12-user test. With 20 users and 5.4M tokens it was 1.1 to 1.2 s.
- About 600 tok/s with one stream is the best case of one coding prompt. The means are 512 (code), 537 (structured) and 252 (prose).
- Cold prefill is about 1 % slower with the pool.
- After a restart, one of four bursts of 20 returning sessions was mostly recomputed.
- What was never tested is listed in [known limitations](docs/limitations.md). Read it before you promise anything.
- Memory-size, clock or firmware changes to GPUs are not part of this project. It only expects 80 GB per GPU and working
  peer-to-peer.

When you report to the user, separate three things: what you **checked** on their system, what this repository **measured** on its own
machine, and what you only **expect**.

## Where to read on

| Question | File |
|---|---|
| How does it work in detail? | [docs/architecture.md](docs/architecture.md) |
| Which setting does what, and how much memory does it need? | [docs/tuning.md](docs/tuning.md), [.env.example](.env.example) |
| Where do the numbers come from? | [docs/benchmarks.md](docs/benchmarks.md) |
| How do I measure this on another machine? | [docs/reproducing.md](docs/reproducing.md) |
| What can go wrong? | [docs/troubleshooting.md](docs/troubleshooting.md), [docs/limitations.md](docs/limitations.md) |
| Which patch changes what? | [patches/README.md](patches/README.md) |
| Can I use the NVMe cache alone? | [nvmekv/README.md](nvmekv/README.md) |

If you work **on** this repository instead of reading it, follow [CONTRIBUTING.md](CONTRIBUTING.md): new behaviour is off by default,
patches replace exact text, and the published numbers belong to the tree in `patches/expected.sha256`.
