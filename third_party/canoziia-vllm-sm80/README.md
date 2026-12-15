# From canoziia/vllm-sm80

`prepare-engram-shm.py` is an unmodified copy of
`models/deepseek-v4.1-flash/scripts/prepare-engram-shm.py` from
[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) at commit
`bbde1802b12e3ad2ad2c458f0d31153f9a65c2aa`, Apache License 2.0 (the [LICENSE](../../LICENSE) of this repository is the same
license text).

It splits the Engram tables of the checkpoint into page-aligned shard files. `scripts/prepare-engram.sh` calls it with the
settings from `.env`. Newer upstream versions have more options; this version is the one the results in this repository were
produced with.
