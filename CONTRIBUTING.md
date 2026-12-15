# Contributing

Bug reports, measurements on other hardware and pull requests are welcome. Results from other GPU counts, other RAM sizes and long
uptimes are especially useful, because they were never tested here.

## Reporting a problem

See [troubleshooting](docs/troubleshooting.md#reporting-a-problem) for what to include. Remove keys, paths and prompt text first.

## Tests

| Command | Needs |
|---|---|
| `tests/host-tests.sh` | bash, g++, Python 3.10+ with numpy; more tests run with the CPU build of PyTorch |
| `shellcheck -x -P SCRIPTDIR/.. $(find . -name '*.sh')` | shellcheck |
| `scripts/verify-image.sh IMAGE` | Docker and the built image |

The CI runs the first two, a Python compile check and a secret scan. It has no GPU and does not build the image. If you change
anything under `patches/` or `nvmekv/`, build the image and say so in the pull request. If you tested on GPUs, add the hardware, the
settings and the output of the benchmark scripts.

## Changing a patch

1. Change the patch script, or the file in `src/`.
2. Build with `SKIP_EXPECTED=1` while you work: `apply.sh` then skips the comparison of the result. The simplest way is to run
   `SKIP_EXPECTED=1 patches/apply.sh <copy of site-packages>` inside a container of the base image.
3. When you are done, update the checksum of each changed file in `patches/expected.sha256`.
4. Add a test that fails without your change.

Rules for patches:

- New behaviour is off by default and has its own environment variable.
- Edits replace exact text and fail if the text is not found exactly as often as expected.
- `patches/expected.sha256` describes the measured version. If it changes, the published numbers no longer apply to the result. Say
  so in the changelog.

## Numbers

Publish a number only with its conditions: hardware, settings, prompt text, number of runs and spread. Include results that did not
get better.

## License

Contributions are accepted under the Apache License 2.0. Code from other projects needs a compatible license and an entry in
[NOTICE](NOTICE).
