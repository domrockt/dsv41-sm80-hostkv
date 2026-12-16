# The machine behind the numbers

Everything in this repository was built and measured on one desktop-class machine.

| Part | |
|---|---|
| GPUs | 4x NVIDIA CMP 170HX (GA100, Ampere, SM80), 80 GB HBM each visible to the driver |
| GPU connection | PCIe 4.0 x16 per GPU, behind a Broadcom PEX880xx switch that shares one PCIe 4.0 x16 uplink to the CPU |
| CPU | Intel Core i5-14600K, 14 cores, 20 threads |
| Mainboard | MSI MPG Z690 FORCE WIFI |
| RAM | 128 GB DDR5 (4x 32 GB) at 4000 MT/s; 123 GiB usable |
| Storage | 7.68 TB Kioxia NVMe drive |
| Software | Ubuntu 26.04.1, kernel 7.0, NVIDIA driver 615.71.09, vLLM in Docker |

The GPUs have no NVLink connection here. All traffic between them goes through the PCIe switch.

## Do we undervolt?

**Not at the moment.** Since the evening of 2026-12-15 the GPUs run at stock voltage with a limit of 200 W each.

| Period | Power limit | Voltage |
|---|---|---|
| Now | 200 W per GPU | stock |
| Production, 2026-12-09 to 2026-12-15 | 300 W per GPU | undervolted: +100 MHz on the core clock curve |
| Test windows and the load test, up to 2026-12-15 | 300 W per GPU | stock |

"+100 MHz" moves the voltage-frequency curve: the GPU reaches the same clock at a lower voltage. Under a power limit it can then
clock higher. The memory clock was not changed.

We went back to stock voltage and a lower limit while we check the stability of this machine under sudden load changes.
**Do not copy +100 MHz as a safe value.** Every card is different.

## Clocks under load

Measured on 2026-12-16 on the production engine, at 200 W and stock voltage. Samples every 0.2 s, only those with at least 50 % GPU
utilization. The ranges are the medians of the four GPUs.

| Load | Core clock | Power per GPU | GPU temperature, highest | Memory temperature, highest |
|---|---|---|---|---|
| Idle | 210 MHz | 46-57 W | 58 °C | not recorded |
| Cold prefill, 99k-120k tokens | 1140-1230 MHz | 189-193 W | 65 °C | 71 °C |
| Decode, 1 stream | 1230-1305 MHz | 192-197 W | 65 °C | 73 °C |
| Decode, 16 streams | 990-1125 MHz | 196-198 W | 68 °C | 76 °C |

- The memory clock is 1728 MHz all the time.
- The highest core clock the driver offers is 1695 MHz. We do not lock the clock below that. **The power limit sets the clock:** it
  was the reported reason in nearly all samples.
- One of the four GPUs is slower than the others (990 MHz against 1095-1125 MHz with 16 streams). It is also the warmest one.
- The power column is the average. Single samples went up to 275 W for a moment, above the 200 W limit. Plan the power supply for
  peaks, not for the limit.

We have not recorded clocks at 300 W.

## What the power limit costs

| Measurement | 300 W, +100 MHz | 300 W, stock | 200 W, stock |
|---|---|---|---|
| Decode, 1 stream, one Python prompt, 512 tokens | 597.5 tok/s | 579 tok/s | 531 tok/s |
| Decode, 16 streams, 256 tokens each, total | 1904 tok/s | 1816 tok/s | 1501 tok/s |

Against 300 W at stock voltage, 200 W takes a third off the power limit and costs 8 % of the speed with one stream and 17 % with 16.
Cold prefill ran at 10.9k-11.2k tok/s at 200 W. The published 12.8k-13.1k tok/s come from other prompts at 300 W, so the two are
only roughly comparable.

Each column is one short run on a different day or engine start, not a controlled A/B test. The commands are
`decode.py --streams 1 --max-tokens 512 --rounds 3` and `decode.py --streams 16 --max-tokens 256 --rounds 4`, see
[bench/](../bench/README.md).

The published results in the [README](../README.md) and in [benchmarks.md](benchmarks.md) were measured at 300 W. **At today's
setting this machine is slower than those numbers.**
