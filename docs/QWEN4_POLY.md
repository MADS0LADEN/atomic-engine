# Qwen4-35B-A3B on strata-poly

This fork has two text engines for the AtomicChat GGUFs. Keep `--family qwen4` for Strata.
Choose `--family qwen4-poly` for Poly's expert cache, CPU experts, growing KV cache and parked
conversations. They can read the same weights. Setup gives Poly its own tokenizer directory,
expert profile and launch configuration.

For the local OpenAI API with MTP, use the [optional setup scripts](../README.md#optional-setup-scripts-and-openai-api).
Setup accepts `--qwen4-metal-fast` on Apple Silicon, `--qwen4-cuda-fast` on
NVIDIA, and `--qwen4-hip-fast` on AMD ROCm/HIP. Any of those options selects
`qwen4-poly` and enables embedded MTP unless you explicitly turn it off.
Ordinary CUDA and HIP setups let the worker detect the draft block.
Ordinary Metal setup keeps MTP off.

```sh
python3 terminal/setup.py --family qwen4-poly --model AD-Q4_K_M-Compact --context 33792
```

On Windows use `python` in place of `python3`. Add `--gguf-dir DIR` to reuse downloaded files.
The catalog includes AD-IQ2_XS, AD-IQ3_S, AD-IQ4_XS, AD-Q4_K_M-Compact, AD-Q4_K_M,
AD-Q5_K_M, AD-Q6_K and Q8_0. Keep both numbered Q8 files together. Directory checks cover all
eight. See the benchmark results for the files actually run.

The local server accepts OpenAI chat requests at `/v1/chat/completions` and Anthropic requests at
`/v1/messages`. It serves one request at a time. Image input, external draft models and
multiple GPUs are outside this port.

<a id="automatic-windows-cuda-settings-for-iq2"></a>

## Automatic CUDA settings

The default CUDA build of `strata-poly` includes a Qwen4 35B stream mixer and
sparse attention reader. Other models keep their existing kernels. A build
configured with `STRATA_GEOMETRY=q4_lite` already has both kernels and reuses them.

The worker reads `general.architecture` from the GGUF. For `qwen4exp` it
checks the layer count, widths, attention heads and other dimensions before
serving. Qwen3.8 Flash-Next shares that architecture name but has different
dimensions and still uses `strata`. Renaming the file does not change dispatch.
On Qwen4 the CUDA startup log reports the model and main build geometries.
The faster kernels can change rounding and the generated text.

### Checking a CUDA package on a GPU

Compare the executable from the unpacked archive with a known Qwen4 35B
`q4_lite` build. Use the same AD-IQ2_XS file and a text file of prompt token IDs.
Use a fresh output directory for each comparison.

```sh
python tools/bench/poly_cuda_compare.py REFERENCE UNPACKED_WORKER MODEL.gguf IDS.txt results --qwen4-iq2
```

This checks the CUDA switches, draft activity and output IDs. It reports median
decode speed after one warmup. Inspect the timings on the same idle GPU.
Include a prompt longer than 2,052 tokens to exercise sparse attention.
For another model, omit `--qwen4-iq2` and use the previous general build as
the reference. The output directory contains both logs and per-request IDs.

### CUDA placement and drafting

For any supported Qwen4-35B-A3B GGUF on one CUDA device, start the native worker with

```powershell
.\strata-poly.exe --serve --model $model --max-context 33792
```

The single-model CUDA worker chooses placement without a VRAM size or
quantization filter. It prefers keeping all experts on the GPU. For a hybrid
layout it can spend up to a sixth of the remaining budget on prompt buffers
after reserving space for KV growth, staging and the VRAM reserve. Mapped
PLE reads can run in parallel. Kernel defaults still depend on GPU support.

With an embedded draft block the worker can enable MTP and replay with a
bounded expert pool. Ranked trimming is Windows-only. Use `--no-draft` or
`--window 1` for ordinary decode while keeping automatic placement.
Set `STRATA_POLY_QWEN4_AUTO=0` to return to manual selection. Fixed expert
counts, frozen placement, locked experts and deferred routing are excluded.

The initial ranking uses IQ2 counts across quantizations of this architecture.
It affects where experts start. Routing still selects experts for each token.
The counts come from the four synthetic requests in
`tools/bench/qwen4_seed_profile.py`. With no profile path it learns in
memory for this run. With `--expert-profile FILE` it prefers an existing
file and saves updates, starting from the built-in counts if FILE is new.
To regenerate the include, run the seed helper, then
`python tools/bench/qwen4_embed_profile.py counts.txt engine/src/poly/qwen4_iq2.inc`.

Fresh CUDA setup lets the worker choose MTP. Existing
configs with drafting disabled stay disabled. Run setup with `--mtp on`
to change that choice. Metal defaults are unchanged.

The individual switches also work for manual testing. Set one to 0 to disable it.

* `STRATA_POLY_QWEN4_PARALLEL_PLE=1` lets the CPU workers fetch the 16 independent
  parts of a mapped embedding row together. It does not lock the table in RAM.
* `STRATA_POLY_QWEN4_POOL_REPLAY=1` lets Qwen4 CUDA MTP replay work with a bounded
  expert pool on one GPU. When the GPU needs a CPU expert, workers can compute
  ready experts while the pool reads missing weights. The workers wait before
  using each missing slot. The normal RAM budget and VRAM resizing still apply.
  Look for `bounded expert pool replay enabled` at startup. With all experts
  mapped or resident, the bounded path is unnecessary.
* `STRATA_POLY_QWEN4_TRIM=1` requires bounded replay on Windows CUDA.
  Windows can run low on commit (space to back private allocations) while
  physical RAM is still available. Discarding clean GGUF pages cannot
  free private commit. This option keeps those pages eligible while there
  is enough physical RAM. Private buffers and parked conversations still
  respond to both limits. An explicit process memory cap keeps full eviction.
  The expert RAM budget and GPU pressure checks stay in effect.

  Under physical pressure the worker stops warming the mapping and asks
  Windows to release the least used pages first. It checks available RAM
  about every 64 MiB until it reaches the existing recovery threshold or
  runs out of eligible pages. Windows controls actual residency. After
  pressure clears, if the entire mapped allowance fits above that threshold,
  the worker can readmit experts on demand. A long prompt can also rebuild
  placement. The emergency release inside that rebuild still drops all
  eligible pages when physical memory is below the hard floor.

Use a separate writable profile per model. The engine updates the counts after
requests. If you already have a learned profile, keep it. For a fresh install,
the optional helper runs four synthetic requests once and saves expert counts.
It uses the AtomicChat Qwen4 tokenizer IDs. Keep an untouched copy if you want
to compare builds from the same starting point.

Manual example in PowerShell, with the CUDA runtime on PATH and the model path in
`$model`. The last command starts the native stdin/stdout worker.

```powershell
$exe = ".\build\strata-poly.exe"
python tools/bench/qwen4_seed_profile.py $exe $model iq2-seed.txt
Copy-Item iq2-seed.txt iq2-live.txt
$env:STRATA_Q80_ROWS1 = "1"
$env:STRATA_EXP_MODE = "8"
$env:STRATA_POLY_QWEN4_PARALLEL_PLE = "1"
$env:STRATA_POLY_QWEN4_POOL_REPLAY = "1"
& $exe --serve --model $model --expert-profile iq2-live.txt --ple-io mmap `
  --qwen4-mtp --window 2 --lookup 0 --max-context 33792 --kv fp16 `
  --vram-reserve-mib 512 --conversation-cache-mib 0
```

On native Windows with one CUDA GPU, `--host-budget-mib N` optionally shares
N MiB across CPU expert slots, retained file pages, pinned scratch buffers and
saved conversations. Other allocations can take the process above N MiB.
The worker also checks available RAM and Windows commit space before admitting
work. It can reduce the expert target or refuse a request. If a request reports
`reason=managed_budget`, release unused saved states or reduce the request.
Omit this option to keep the usual memory policy.

Omitting `--ram-experts-mib` keeps automatic budgeting. Adding
`--ram-experts-mib -1` maps all CPU experts and can increase the working set.
The OS can reclaim file pages. This mode still responds to memory pressure,
but has no explicit expert RAM budget. A change in placement can change
floating-point rounding, the generated continuation and MTP acceptance.

For a targeted check, run `python tools/bench/qwen4_pool.py EXE GGUF IDS` with
at least 127 space-separated token IDs. It checks live cache shrink and growth
separately from token equality with fixed placement and GPU-only prompt experts.

Add `--pressure-floor-mib 14000` to that check to exercise eviction on
the 16 GiB Legion. This enables ranked trimming in its bounded process.
Check stderr for `trim mapped experts` and actual pressure events. Choose
the floor for the machine. A machine with ample free RAM may never trim.

### CUDA auto measurements

[Per-request results](qwen4-cuda-auto.csv) compare the previous worker
(`cea172d10` engine code with explicit `--qwen4-mtp`) with `3ecf0da55`
using the native command above. Both ran on Windows. Legion used an RTX 4070
Laptop (8 GiB VRAM, 15.73 GiB visible system RAM). MSI used an RTX 5090
Laptop (24 GiB VRAM, 31.42 GiB visible system RAM). Linux was not measured.

Each process read 2,048 tokens and then 32,768 tokens of repeated text.
Each request generated 128 greedy tokens without prefix reuse. Decode measures
127 intervals after the first token. TTFT starts when sending token IDs to a
ready worker. It excludes loading and tokenization. The CSV includes input
hashes and whether the two runs returned identical token IDs. Placement,
available memory, file cache state and MTP acceptance can vary. Each row is
one observation. Legion IQ2 already used the same policy before this change.

Each pair shows previous → automatic. Rates are tokens/s and TTFT is in seconds.

| Machine | File | Input | Prefill | Decode | TTFT |
|---|---|---:|---:|---:|---:|
| Legion | IQ2_XS | 2K | 751 → 807 | 59.1 → 62.8 | 2.73 → 2.54 |
| Legion | IQ2_XS | 32K | 1026 → 1029 | 52.2 → 58.5 | 31.96 → 31.85 |
| Legion | IQ3_S | 2K | 470 → 633 | 25.0 → 39.7 | 4.42 → 3.24 |
| Legion | IQ3_S | 32K | 1004 → 1179 | 25.9 → 37.6 | 32.78 → 27.80 |
| Legion | Q4_K_M-Compact | 2K | 398 → 475 | 21.5 → 31.4 | 5.25 → 4.32 |
| Legion | Q4_K_M-Compact | 32K | 963 → 1124 | 21.4 → 27.1 | 34.21 → 29.16 |
| MSI | IQ2_XS | 2K | 185 → 1195 | 81.3 → 158.6 | 11.05 → 1.72 |
| MSI | IQ2_XS | 32K | 2751 → 2843 | 102.1 → 154.6 | 11.91 → 11.53 |
| MSI | IQ3_S | 2K | 998 → 1499 | 107.4 → 151.6 | 2.05 → 1.37 |
| MSI | IQ3_S | 32K | 3378 → 3529 | 114.6 → 156.5 | 9.71 → 9.29 |
| MSI | Q4_K_M-Compact | 2K | 894 → 1259 | 76.5 → 142.8 | 2.30 → 1.64 |
| MSI | Q4_K_M-Compact | 32K | 2954 → 3118 | 84.3 → 121.5 | 11.14 → 10.54 |

For Legion Compact we used a fresh baseline after an unusual device-wide
VRAM spike during the first attempt. In a separate live IQ3 check, increasing
and then lowering the VRAM reserve changed GPU slots from 2,053 to 1,355
to 2,238 on Legion and from 10,496 to 3,345 to 10,496 on MSI. Each step
generated 32 tokens with MTP in the same process.

The working set and available physical RAM were sampled every 100 ms during
each request. GPU usage is device-wide, sampled every 500 ms, cumulative
through that request. Short peaks can be missed. The engine also checks
commit headroom. A blank pool size means no bounded pool was reported.

On Legion the new Compact run used more RAM. At 32K its sampled peak working
set rose from 5.14 to 7.20 GiB and minimum available physical RAM fell from
5.94 to 3.79 GiB. The worker released buffers under pressure. Separate IQ3
checks honored a 1,024 MiB expert budget with drafting disabled and with
automatic selection disabled. Five of twelve before/after pairs had identical
output IDs. These timings do not establish equivalent output quality.

On MSI, IQ2 and IQ3 held all 10,496 experts on the GPU. Compact used hybrid
placement. First requests varied considerably. In a separate warm IQ2 check
at 2K the previous and new workers reached 180.5 and 169.3 tokens/s with
TTFT of 607 and 590 ms. Do not infer a sustained speedup from the first run.
To isolate mapped PLE reads on the new worker, we ran serial, parallel,
parallel and serial in separate processes. After one warm-up per process,
six requests per setting gave medians of 178.5 and 179.4 tokens/s and
560 and 555 ms respectively. No prompt prefix was reused.

### Earlier Legion IQ2 measurements

With just the native command above, one earlier run on the Legion below selected
4649 MiB for experts. It reached 61.57 / 59.10 tokens/s at 2K / 32K,
with TTFT of 2.425 / 31.803 s. The largest sampled decode working sets
were 5.47 / 5.75 GiB. No external profile or environment settings were
used. Auto budgets vary with available memory.

Earlier manual runs follow.

One run per setting, RTX 4070 Laptop 8 GiB, i7-14700HX, 15.73 GiB visible
to Windows, IQ2_XS, MTP, 128 generated tokens. Each process read the same
2,048-token input followed by the same 32,768-token input with no prefix
reuse. TTFT excludes model loading and tokenization. The long input repeats
text. File cache state, generated tokens and MTP acceptance can vary.

| Expert setting | Decode 2K / 32K (tokens/s) | TTFT 2K / 32K (s) |
|---|---:|---:|
| Base e70e6cbe0, no profile, Auto selected 1024 MiB | 36.87 / 34.37 | 3.46 / 35.10 |
| Both switches, seed, fixed 1024 MiB | 51.07 / 48.42 | 3.10 / 34.10 |
| Both switches, seed, Auto selected 3691 MiB | 60.76 / 56.17 | 2.57 / 33.72 |
| Parallel PLE, seed, all CPU experts mapped | 65.60 / 62.38 | 2.99 / 34.24 |

Each seeded run started with a fresh copy of the same four-request profile.
The fixed-budget comparison includes both the profile and the code changes.
With the profile alone and 1024 MiB the 2K run reached 42.22 tokens/s.
At 32K the largest sampled process working set during decode was 5.25 GiB
with the experimental Auto run and 9.26 GiB with all CPU experts mapped.
These samples exclude the GPU and do not measure the system file cache.

### Windows memory pressure

On the same Legion, with both original switches, the seed, a fixed
3691 MiB expert budget and an intentionally high
`--conversation-cache-min-free-mib 6300`, one run per build gave the
following results. The second build enabled `STRATA_POLY_QWEN4_TRIM=1`.

| Policy | Decode 2K / 32K (tokens/s) | TTFT 2K / 32K (s) | Sampled decode working set 2K / 32K (GiB) |
|---|---:|---:|---:|
| Full release | 52.58 / 46.07 | 2.467 / 34.090 | 4.13 / 3.10 |
| Ranked release | 59.08 / 51.95 | 2.522 / 33.799 | 4.41 / 4.58 |

The worker retained more mapped weights within the same allowance.
Each working set is the largest of five samples. MTP acceptance differed.
This is a pressure test. It does not establish a speedup with ample memory.
With a 14000 MiB test floor the live GPU cache went from 3568 to 2814
to 3907 slots. A separate fixed-placement run matched all 96 output IDs
against unrestricted mapping. These checks did not isolate lazy readmission
after host pressure clears.

With the normal host floor and Auto, ranked release selected 4062 MiB
and reached 60.89 / 56.41 tokens/s with TTFT of 2.341 / 33.860 s.
Sampled working sets reached 4.90 / 5.14 GiB. The earlier Auto run used
a different budget, so use the fixed-budget pair above to compare policies.

## Memory and guesses

On Metal, pass `--kv q8_0` to `strata-poly` to compress the keys and values
of both the main model and the optional draft layer. Qwen4 defaults to FP16.
The weight file stays the same. Rounding can change the generated text and
which proposals MTP accepts. CUDA still uses FP16 for this model.

With MTP there are eleven attention layers. Per token and layer, K and V
together use 2048 bytes in FP16 or 1088 bytes with signed 8-bit codes and
one FP16 scale per 32 values. At 32768 populated positions that saves
330 MiB (704 down to 374 MiB). The separate 352 MiB attention index stays
in FP32. These are payload sizes. Actual allocations grow in chunks and
include scratch space, recurrent state and the expert cache.


* `--ple-io mmap` lets the operating system page the n-gram embedding table in as needed.
* `--ple-io ram` requires the entire table to stay in physical RAM. Startup fails if the OS refuses
  the lock. Compact needs about 10.73 GiB for this table alone.
* The default `--ple-io auto` attempts the lock only when available host memory exceeds the GGUF
  size by 4 GiB. It falls back to mmap. Check the startup line for the actual choice. Poly budgets
  its expert cache after this decision.
* CUDA can select MTP automatically as described above. Metal keeps it off by default.
  With MTP enabled, the embedded layer proposes one token from the full
  vocabulary. The trunk verifies it. Rejected rows are discarded. No extra download is needed.
  Direct binary users select `--qwen4-mtp --window 2 --lookup 0` or `--no-draft --window 1 --lookup 0`.

Poly keeps four residual streams, the recurrent layers, the two previous token IDs and nine
convolution rows. The attention index groups four positions at a time. A query sees up to 512
earlier groups and its own causal tail. The first query that must drop a group is at zero-based
position 2052. The saved KV rows include raw index keys and completed summaries. This costs
30 KiB per context token for the trunk and another 3 KiB with MTP, before allocation rounding,
recurrent state and scratch space. The port uses FP16 attention KV. On Metal, Poly can replay the fixed recurrent
layers. It still computes the position-dependent PLE lookup and attention for each request.
Use `--no-graphs` to disable replay or `--no-metal-optimize` to disable the specialized path.

### Automatic prompt batches and long context

The Qwen4 CLI defaults to `--prompt-batch auto` on CUDA and Metal. A numeric
value keeps the fixed batch path. Remove any numeric override in a saved
launch configuration to use auto.

At load, Poly estimates the space for the actual expert tensors, KV growth
through the configured context, staging, reserve and candidate scratch layouts.
It prefers keeping all experts on the GPU. For a partial fit it budgets one
eighth of the remaining space for prompt scratch, with a 64-row fallback.
The ceiling is 2048 rows. The estimate cannot guarantee residency.

Before each text read, Poly limits the span by unread tokens and projected KV
growth in the current memory budget. If the next page already needs eviction,
the usual cache manager handles the read. The allocated scratch ceiling stays
fixed until reload. This differs from Strata's temporary expert-slot loans.
Set `STRATA_POLY_QWEN4_TRACE=1` to see the span and batch limit. Checkpoints,
the Metal attention boundary and the final logits token can split calls further.

On Metal the optimized sparse path shares KV reads across query heads. On CUDA
the compatible FP16 path feeds selected cells from Poly's KV cache into Strata's
attention kernel. Poly still owns the cache and its growth.

On CUDA, set `STRATA_POLY_QWEN4_PROMPT_MMA=1` to try Strata's tensor-core
attention for sparse prompt batches of more than two tokens. It uses the same
selected positions and buffers. Rounding can change generated tokens.
The default is off. Unsupported launches fall back to the usual kernel.
Decode and two-token MTP verification keep their usual kernel.

On CUDA, set `STRATA_POLY_QWEN4_BATCH_PLE=1` to distribute prompt rows
across CPU workers when parallel mapped PLE reads are enabled. This applies
to batches of at least 16 tokens. By default workers share the heads of
each row. Both paths use the same two preceding token IDs.

#### Single requests with AD-IQ3_S and embedded MTP

Both machines chose 2048 and loaded all 10496 experts. Each read the same
token IDs, first 2048 then 32768, with no reused prefix or warm-up request.
Context limit 33792, FP16 KV, window 2, lookup off, 128 greedy output tokens.
TTFT includes the first token and excludes model load. Decode measures the
remaining 127 token intervals. Outputs differed between backends.

| Machine | Input | Prefill tok/s | TTFT s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 Laptop, 24 GiB | 2048 | 1943 | 1.056 | 172.16 |
| RTX 5090 Laptop, 24 GiB | 32768 | 2784 | 11.780 | 187.62 |
| M4 Max, 48 GiB | 2048 | 740 | 2.766 | 74.05 |
| M4 Max, 48 GiB | 32768 | 835 | 39.256 | 80.69 |

CUDA used RAM PLE, a 512 MiB reserve, Q80_ROWS1=1, EXP_MODE=8 and the
Qwen4 CUDA switches GRAPHS, ATTN, GROUP and MTP enabled with MIX=bf16.
Metal used mmap PLE and `--qwen4-metal-fast`. These runs do not isolate the
effect of batch size or check eviction. In the earlier MSI Strata comparison
with context limit 9216, the log reported an 8192-token auto chunk despite
the argument `--prefill auto:256`.

### Metal prompt and decode changes after 0ff479204

Strata's Metal window prepares the token lookups before submitting the
layers. Poly now does this for verification pairs and prompt batches too.
The two previous IDs still come from the sequence. A small scratch array
(8 bytes per batch row) lets the GPU update them at each rollback boundary
without waiting for the host. Long convolution segments read their taps in
parallel and publish the last nine rows before the next snapshot.

The index scorer shares a summary across up to four queries. Sparse attention
stages eight query heads per KV tile and applies the gate during the merge.
This follows Strata's grouped attention while keeping Poly's FP16 KV layout,
FP32 index reductions and tie order.

For fully GPU-resident IQ3_S trunk layers, one dispatch reads the current
expert slots, computes gate and up, applies clamped SwiGLU and writes the
Q8_1 input for the down product. Partial placement uses the existing path.
The targeted Metal checks compared both gate formats byte for byte and
checked index scores, attention and convolution against separate operations.

On the same M4 Max and IQ3_S setup as above, one request per length gave

| Input | Prefill tok/s | TTFT s | Decode tok/s | MTP accepted |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1035 | 1.979 | 108.88 | 55/68 |
| 32768 | 984 | 33.330 | 106.27 | 56/70 |

Both 128-token outputs matched 0ff479204 exactly. Draft acceptance and
machine conditions varied between runs. These observations do not isolate
the contribution of any single kernel.

In a separate short check (43 input tokens, context 9216, batch 64, one
prior two-token request), decode reached 124.57 tok/s and TTFT was 222 ms.
The earlier 116.66 tok/s below is a five-run median for a short prompt.
With a 31000 MiB reserve the cache shrank from 10496 to 2018 slots and
generation used CPU experts too. Restoring the reserve brought back all
10496 slots and reproduced the original 16-token recovery sample.

### Qwen4 IQ3 context comparison on MSI

[Per-request results](qwen4-msi-iq3-context.csv) cover AtomicChat
`Qwen4-35B-A3B-AD-IQ3_S.gguf` on Windows, RTX 5090 Laptop with 24 GiB
VRAM and 32 GiB RAM. Both engines used resident experts, RAM PLE, FP16 KV,
a 512 MiB reserve, a 33,792-token limit, greedy sampling and one MTP guess.
Strata used its native pack and separate draft from the same model. Atomic
used the embedded draft. Automatic prompt batches were capped at 2,048
in Atomic and 8,192 in Strata on this machine.

The table gives medians of three requests except where marked. The range
shows the slowest and fastest decode in those three requests.

| Input | Engine | Prefill (tok/s) | Decode (tok/s) | Decode range | TTFT (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2048 | Atomic before | 4872 | 183.04 | 179.8–186.0 | 0.431 |
| 2048 | Atomic after | 4962 | 191.31 | 185.7–191.5 | 0.423 |
| 2048 | Strata | 2615 | 200.59 | 200.4–200.7 | 0.789 |
| 2048 | llama.cpp (one run) | 1658 | 123.28 | — | 1.271 |
| 32768 | Atomic before | 2811 | 187.82 | 186.7–192.0 | 11.670 |
| 32768 | Atomic after | 3646 | 204.66 | 179.9–205.7 | 8.999 |
| 32768 | Strata | 3850 | 201.57 | 201.6–201.6 | 8.518 |
| 32768 | llama.cpp (one run) | 3270 | 121.17 | — | 10.055 |

Each comparison row is one 128-token response after a 16-token warmup at
the same input length. An unrelated request between them clears prefix
reuse. The hashes cover decimal token IDs joined by single spaces. Prefill
uses engine timings. TTFT runs from sending the native request to receiving
the first token. Decode divides 127 by the seconds between the first and
last streamed tokens. These timings exclude loading, HTTP and tokenization.

The baseline enabled graph, attention and MTP replay, grouped experts,
BF16 mixer mode, Q80_ROWS1 and expert mode 8 manually. Later builds used
defaults. The packed variant adds direct Q8_1 output. The resident-pairs
variant also changes timing probes, PLE transfers and dependent launches.
The final code is `96b0aac5b`. The intermediate `packed` rows are a local
experiment. The comparison rows are single observations. Use the three
repeat rows per Atomic or Strata build and input length for medians. Every repeat read
the full prompt. Each length had its own warmup. Strata and Atomic can
generate different replies, so the CSV includes draft counts and output hashes.

The llama.cpp rows come from an earlier single run with the same prompt
hashes, model, context limit, FP16 KV and one MTP draft. Its streamed HTTP
measurement includes local transport overhead.

To reconstruct the inputs, take the 8,192-token case from
`tools/bench/qwen4_metal.py` with the Qwen4 tokenizer as `ids`.

```python
short = ids[:2020] + ids[-28:]
long = [198] + ids[:16] + (ids[16:-28] * 5)[:32723] + ids[-28:]
```

### MSI CUDA measurements and defaults

See [the MSI results](qwen4-msi.csv) for the RTX 5090 Laptop (24 GiB VRAM,
32 GiB system RAM, Windows). These switches apply only to Qwen4 in strata-poly.
The CUDA engine checks the first layer's stream mixer. Compatible Q8_0
and Q5_K layouts use graph replay, attention replay, fused projections and
grouped verification by default. Q8 stays packed. Q5_K expands to BF16 and
Poly charges the extra memory before sizing the expert cache. Set
`STRATA_POLY_QWEN4_CUDA_MIX=1` to keep Q5_K packed on smaller cards.
To request MTP explicitly, use `--qwen4-mtp --window 2 --lookup 0`.

For the native executable, add `--qwen4-cuda-fast` to use the same kernel
defaults on other compatible CUDA cards. The RTX 4070 Laptop already gets
these defaults in automatic mode.
It ignores `STRATA_FREEZE_EXPERTS` and `STRATA_GPU_EXPERTS` so the expert
cache can resize. Explicit kernel environment overrides still take precedence.
The native fast flag allows automatic draft selection. Use `--no-draft`
for ordinary decode. Native `--serve` reads token IDs
on stdin. The setup commands above start the HTTP server.

Set overrides before launch. The Qwen4 CUDA switches accept 0 to disable them.
On sm_120 and in automatic mode on sm_89 the single-model executable defaults `STRATA_Q80_ROWS1=1`
and `STRATA_EXP_MODE=8` for these layouts. Library callers control those
two process-wide settings themselves.

CUDA reads the two PLE history IDs during the existing input wait. The
saved recurrent state remains authoritative after rollback. Prompt segments
of nine or more rows compute the convolution in parallel before saving the
next history. Sparse attention shares index keys across four queries and keeps
the original stable selection rule, live KV pages and scratch budget.
Replay copies the PLE rows and token IDs together from a small pinned host
buffer. Fully resident passes can overlap dependent launches on the same
cards as Strata. Set `STRATA_DF_PDL=0` to disable that overlap.

For one or two rows the Qwen4 GDN path combines convolution, normalization
and gate preparation in one launch. Smaller thread blocks distribute the
state update across more GPU cores. Verification still saves the first row
in Poly's rollback buffers. Longer batches and other snapshot masks use the
general recurrence. For compatible Q8 projections, GDN, sparse attention
and the shared expert write Q8_1 activations directly into Poly's existing
scratch space. Disable this with `STRATA_POLY_QWEN4_CUDA_QFUSE=0`.

When a whole CUDA pass runs without CPU expert misses, the layer combines
the shared gate, weighted expert sum and residual update in one launch.
The hybrid path adds the CPU contribution before updating the residual.
Both paths read the current expert slots.

For resident greedy CUDA verification with a two-token window and no lookup
candidate, the CLI checks a computed draft even when its confidence is low.
The main model still decides whether to accept it. This avoids paying for a
draft and then recording a separate single-token pass. It starts with a pair
and skips single-token timing probes while more than 35% of the last 32
resident proposals in this request were accepted. This uses the existing
estimate for the extra cost of a second row. The usual confidence and timing
policy applies when some experts leave VRAM.

In a CUDA `q4_lite` build, the optional `poly_qwen4_cells_test` target checks
parallel PLE against serial CUDA and compares sparse selection with a stable
CPU sort, including tied scores and live positions. The optional
`poly_qwen4_gdn_test` compares one and two rows with the general CUDA path
and checks that rejecting the second token restores the single-row state.
It also compares all three packed activation buffers with the native quantizer.

* `STRATA_POLY_QWEN4_CUDA_GRAPHS=1` enables the original replay experiment below.
* Use `STRATA_POLY_QWEN4_CUDA_ATTN=1` to replay attention while the query sees
  every completed group. The index kernels read the live position on the GPU
  and keep building summaries. Compatible CUDA builds continue replay beyond
  position 2052. Set `STRATA_POLY_QWEN4_CUDA_SPARSE=0` for the old fallback. Host PLE and ring KV attention stay outside replay.
  `--no-graphs` disables both replay switches.
* `STRATA_POLY_QWEN4_CUDA_MIX=1` uses Strata's fused stream mixer for compatible
  Q8 projections on one or two rows. It reads the GGUF blocks
  directly. This changes arithmetic. On IQ3 the first 67 output IDs matched
  the original replay run, then the replies differed. On IQ2 the Q5_K projections
  instead share one quantization of their input. All 128 IQ2 IDs matched on this prompt.
* `STRATA_POLY_QWEN4_CUDA_MIX=bf16` additionally expands Q5_K mixers at load
  for Strata's BF16 kernels. Poly budgets this before placing experts. For IQ2
  this adds about 423 MiB of dense weights, calculated from the GGUF shapes.
  With MTP, decode rose from 150.90 to 163.47 tokens/s, but TTFT rose from
  78.49 to 103.84 ms. The ninth output token changed. Use `--compare bf16`
  to measure this option against the original replay.

For single-token CUDA decode, PASS and QFUSE correspond to the historical
`pass+fusion` rows. Use `--no-draft --window 1 --lookup 0` with the native engine. PASS prepares
the layer 1 embedding from the saved token history before launching the layers.
This lets one CUDA graph run the layers with GPU routing and a paired router
and shared gate projection. It reads Poly's live expert slots. When some experts
are on the CPU, Poly can signal the host from the GPU for missing experts.
Set `STRATA_POLY_BELL=0` to disable this option. When sparse replay is unavailable or a snapshot is needed, Poly uses its layer path. QFUSE lets
the stream mixer write the quantized input for the following products directly.
Set `STRATA_POLY_QWEN4_CUDA_PASS=0` to disable single-token pass replay or
`STRATA_POLY_QWEN4_CUDA_QFUSE=0` to disable fused quantization.

With embedded drafting, `STRATA_POLY_QWEN4_CUDA_MTP` controls the path
marked `paired`. It enables replay of a verification pair with a
checkpoint after its first token, including the embedding history needed on
rejection. Greedy verification can return the selected IDs from the GPU.
Sampling, penalties and requests for logits keep the host path. Prompt and
accepted rows only update the draft attention caches. The draft graph reads
a separate slot table while all experts fit. A partial cache uses the usual
draft router and can send verification misses to the CPU. Poly tracks draft
timings separately for full and partial placement so a slow hybrid request
does not suppress proposals once the cache grows back.

Set `STRATA_POLY_QWEN4_CUDA_GROUP=0` to disable the path marked `grouped`.
Poly resolves the current slot addresses for each group of one or two rows.
Compatible layers use Strata's native grouped products, including the draft
layer when resident. Other layouts keep the existing products. Placement,
CPU misses and eviction still go through Poly. Set `STRATA_POLY_QWEN4_TRACE=1`
to log the first grouped calls and draft graph sizes.

After accepting a pair in greedy decoding, the first draft cell already
exists. When the next cell fits and all experts are resident, one graph writes
the outstanding cell and the next anchor, then runs the experts and output
projection only for the anchor. Poly computes attention for both rows.
Rejection, cache growth, partial placement and the sparse cutoff retain the
separate commit and draft steps. Grouped products can change rounding and
the resulting tokens.

The CSV uses the first 43-token example in `tools/bench/qwen4_metal.py`, greedy
sampling and three 128-token replies after warmup. Each request read all 43 tokens.
TTFT measures native request to first streamed token. Decode counts the remaining
127 tokens between the first and last. Both columns are medians. Load time, HTTP
and tokenization are excluded. Accepted and offered guesses are totals.
Distinct replies count different token sequences among those three runs.
The IQ2 default rows are a separate check with all three environment variables
unset. All six replies matched the explicit BF16 runs. With the optimized IQ3
settings the MTP replies matched the replies without MTP on this prompt.
This does not measure general answer quality.

Both engines used 2048 context positions, the same AtomicChat AD files and
PLE held in RAM. Strata used its native packs, resident experts and a two-token
window. Its `native` rows have no draft model. For `native+mtp` we used
`--mtp DIR --mtp-hnorm stream --spec 2 --suffix-draft 0 --lookup-max-t 1`.
Each directory came from block 40 of that same GGUF. The expert blocks kept
their original quantization. Strata takes separate embedding and hidden
projections, Q8 projections and BF16 mixer and router weights. The GGUF
norms already include their offset. We used the full vocabulary in both
engines. Differences in arithmetic and acceptance can change the continuation.

Poly used FP16 KV, prompt batches of 64, a 512 MiB
VRAM reserve and automatic expert placement. All IQ2 and IQ3 expert calls ran on
the GPU. Compact needed CPU experts too. We requested `--lock-experts` for the
optimized Compact runs. The OS can limit locking. The baseline allowed mapped
CPU experts. Compact replies varied even within a single configuration.

With paired verification, all three IQ2 and all three IQ3 replies matched
the previous Poly MTP runs. Compact had three distinct replies in each set.
Median time from request to token 128, computed per request, was 772, 656
and 781 ms for paired Poly in IQ2, IQ3 and Compact order. Strata with MTP
took 767, 740 and 830 ms. Strata decoded faster on all three.

With grouped products, median time to token 128 was 735, 618 and 772 ms
respectively. Logs confirmed two-row draft graphs on IQ2 and IQ3. Their
first differences from Strata were at token 93 and 98. Compact used CPU
experts and separate draft steps. Its three replies differed and its decode
range was 139–203 tokens/s. Its median TTFT increased from 107 to 125 ms
relative to paired Poly. The Strata and paired rows are earlier runs on the
same MSI with the same prompt and limits.

For the same 43 input tokens, the engines reported these median prompt
rates in tokens/s. They exclude token generation. Fixed request costs matter
on such short prompts.

| Quantization | Paired Poly | Grouped Poly | Strata with MTP |
| --- | ---: | ---: | ---: |
| IQ2_XS | 456.0 | 455.5 | 227.0 |
| IQ3_S | 634.1 | 652.8 | 239.4 |
| Q4_K_M-Compact | 507.5 | 485.8 | 217.3 |

One grouped IQ3 request with 2036 fresh tokens reached 1195.9 tokens/s
(1702 ms, context 4096). We have no matching long Strata run here.

To compare the original replay with both changes, save the first example's IDs
as space-separated numbers. Use a new output directory each time.

```sh
python tools/bench/qwen4_cuda.py EXE GGUF IDS OUT --compare both --resident --context 2048 --prompt-batch 64 --vram-reserve 512
```

Use `--compare attention` to leave the mixer unchanged. For the sparse transition
and live resize check on IQ3, use context 4096 and append
`--mtp-only --boundary LONG_IDS --reserve 10000`. LONG_IDS contains the 8192-token
example. The check starts generation at 2036 tokens and compares 48 output IDs.
Choose the reserve for the card. It must force some expert calls onto the CPU.

For the single-token check use `--compare decode` instead of `--compare attention --mtp-only`.
This holds the mixer format and attention replay constant. With a boundary file
and a reserve, it also checks 48 generated tokens after restoring the cache.

Use `--compare paired` for MTP with the same boundary and reserve arguments.
The script holds the mixer and attention settings constant. It checks short
outputs with all experts resident and compares the long continuation before
and after resizing. Different adaptive windows can change the output.

Use `--compare grouped` with the same arguments to compare token IDs with
the same grouped arithmetic on both sides. The reference selects the best
token on the host (top-k of one), which keeps commit and draft separate.
The candidate uses greedy device picks. Host logit transfer adds latency,
so this check cannot isolate the speed of joining the steps.

On MSI the grouped IQ3 candidate differed from the earlier ungrouped
reference on both prompts, so that comparison failed its exact ID check.
With grouped products on both sides, the separate host top-1 reference
matched all 128 short and 48 boundary IDs from the candidate. The logs
showed a two-row draft graph only for the candidate. This checks those
continuations, not all prompts or model quality.

Raising the reserve reduced 10496 slots to 6948 and the pressure guard
trimmed them to 6926. The CPU handled 858 of 15720 calls. After restoring
all slots, the engine reused 2035 prompt tokens and reproduced all 48
boundary IDs. All 17520 expert calls then ran on the GPU.

In the paired IQ3 check, the reserve reduced the cache from 10496 to 6949
slots. The CPU handled 1101 of 16032 expert calls during the hybrid request.
Restoring the reserve to 512 MiB restored all slots. The next request reused
2035 prompt tokens and all 48 output IDs matched the original continuation
across position 2052. This checks restoration. The hybrid reply itself differed.

In the IQ3 single-token check, both paths produced the same short reply and
the same 48 IDs across the sparse cutoff. Raising the reserve to 10000 MiB
reduced the cache from 10240 to 7064 slots. The hybrid request used the CPU
for 751 of 15360 expert calls and its output changed. Restoring the reserve
brought back all slots and reproduced all 48 original IDs. Both requests
reused 2035 tokens. On Compact in the short benchmark, the Windows pressure
guard trimmed the cache to 10104 slots. Two of three replies matched the
earlier attention+mix runs. These comparisons are against Poly.

On this separate IQ3 MTP check, attention replay alone raised median decode
from 144.42 to 165.94 tokens/s. TTFT was 79.36 and 78.28 ms. All three short
replies and the 48 tokens across the sparse cutoff matched. With the reserve,
the cache shrank from 10496 to 6899 slots. The hybrid reply changed. After
restoring all slots, Poly reused 2035 tokens and reproduced the first 16 IDs
of the original long-prompt reply. This checks those inputs only.

### Earlier CUDA replay measurements on Compact

These earlier runs predate the CUDA defaults above. Poly still places
experts, grows KV and resizes the cache during use.

On Windows with AD-Q4_K_M-Compact, FP16 KV, mmap PLE and automatic expert placement,
we timed three greedy replies to the 43-token prompt from `qwen4_metal.py`.
Each reply generated 128 tokens. Median streamed decode rates in tokens/s:

* RTX 5090 Laptop, 24 GiB. Replay changed 51.8 to 78.1 without MTP and 60.4 to
  106.2 with MTP. Individual runs varied widely.
* RTX 4070 Laptop, 8 GiB. Replay changed 42.1 to 43.8 without MTP and 55.4 to
  52.3 with MTP.

These are throughput observations. Greedy outputs differed. Even with replay off
and the same 8500 experts fixed on the 5090, repeated replies diverged. Exact
replay parity on Compact remains unverified.

In separate runs with replay on, median time to the first token without and with
MTP was 261 and 298 ms on the 5090 (8500 fixed slots), and 260 and 265 ms on the
4070 (automatic placement, 64-token prompt batch). These settings differ from
the throughput runs above.

With replay and MTP, raising and releasing the reserve exercised CPU fallback.
The cache grew back from 7502 to 9790 slots on the 5090 and from 836 to 1558 on
the 4070. Both reused 257 tokens of a parked 258-token prompt. The 4070 continuation
changed after resizing.

To reproduce, save the first prompt from `cases()` as space-separated token IDs.
Run `python tools/bench/qwen4_cuda.py EXE GGUF IDS NEW_OUTPUT_DIR --reserve MIB`.
We used 5500 MiB on the 5090 and 2400 on the 4070. Omit the reserve to skip resizing.
For a separate repeatability check set `STRATA_GPU_EXPERTS` to a count that fits,
omit the reserve and compare the cache hashes in the logs. Unset it afterwards.

### Short requests on Metal

On the M4 Max with 48 GiB, we timed the same 43-token prompt three times after
warmup, with polling on, mmap PLE, automatic placement and no reused prompt tokens.
Median time from the native request to the first token, followed by median streamed
decode speed, with MTP off and then on:

* AD-IQ2_XS. 228 ms and 54.6 tokens/s, then 237 ms and 72.4 tokens/s.
* AD-IQ3_S. 225 ms and 77.4 tokens/s, then 230 ms and 108.0 tokens/s.
* AD-Q4_K_M-Compact. 235 ms and 85.9 tokens/s, then 304 ms and 60.8 tokens/s.
  One MTP request took 27.4 seconds to return its first token. With a 64-token
  prompt batch we also observed a long pause during decode. A process sample
  caught the main thread refilling the expert cache during a resize.

The files use different formats even outside the routed experts. IQ2 uses Q5_K
for stream mixing and Q6_K for many dense projections. IQ3 uses the fast Q8
path there. Only Compact matches the fused expert path. With one input token
and 12 output tokens, Metal profiling level 2 counted 24041, 15317 and 10517
dispatches respectively. This profiling mode changes scheduling. Use ordinary
runs for throughput. MTP acceptance also depends on the prompt.

### Metal decode and memory

The Qwen4 kernels read the current Poly expert slots. They keep no second copy of the experts.
When all slots are present, supported Compact layers can read the selected weights directly.
The trunk can run the router and shared projections together for one token or a verification pair.
When the cache shrinks, Poly discards recordings that reference the old buffers and resumes
hybrid routing. Split attention uses the existing score buffer only when the partial results fit.
Metal recordings themselves can hold resources while active.

On an M4 Max with 48 GiB, Compact, mmap PLE and MTP off, increasing the requested reserve
to 22000 MiB reduced the expert cache from 10240 slots to 906 with polling enabled. The split depends on
free memory. The hybrid request reused 8191 prompt tokens and ran 2555 of 10560 expert calls on the CPU. After releasing the reserve,
Poly returned to 10240 slots during generation. Reopening the original 8192-token prompt
reused 8191 tokens and reproduced all 16 greedy output IDs. This checks recovery in one
process. It does not establish identical output across different CPU/GPU splits.

To exercise that transition, pass the 8192 space-separated input IDs from the benchmark.
The check needs room for full residency at startup and after releasing the reserve.

```sh
STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_resize.py "$POLY" "$GGUF" ids.txt
cmake --build "$BUILD" --target poly_qwen4_parity
"$BUILD/poly_qwen4_parity" shared
```

Other individual kernel cases are `hc`, `attention`, `experts` and `gdn`. Several short-row
products now accumulate directly from float activations. Rounding can change generated tokens.
Strata's Metal attention window uses scaled int8 keys and values and selects positions differently.
Treat its speed as a separate implementation comparison. The two engines have no established
logit equivalence.

The embedded-draft probe restored a checkpoint and rejected a token at a pool boundary.
Its next logits matched the restored replay exactly. On the nine forced-history samples,
the most likely token matched the original Poly port at seven positions and llama.cpp at
eight. Some distributions differed substantially. These samples do not measure answer quality.

Set `STRATA_POLY_QWEN4_SPIN=1` to poll the Metal completion signal for up to 20 ms
while waiting for single-token logits, a draft or a verification window. This can occupy a CPU core.
It defaults to off and applies only with Metal optimization enabled and all experts resident.
Hybrid requests use the regular wait even when the variable is set. The reserve,
eviction policy and conversation cache settings stay the same.

### Compact measurements

On the same M4 Max with 48 GiB, the original Poly port decoded 48.43 tokens/s after
43 input tokens and 29.39 after 8192. With four SIMD groups per Q8 dispatch group and
`STRATA_POLY_QWEN4_SPIN=1`, the medians were **89.57** and **83.40**. These runs used
one-token windows, no lookup and no MTP. The earlier Strata run reached 91.51 and 89.22.
These were separate runs on the same machine. See the [optimized medians](qwen4-metal-optimized.csv)
and the original results below. Set the polling variable explicitly to reproduce the optimized run.

### Two-token verification on Metal

With embedded MTP, the trunk checks the current token and one proposed token together.
The two rows share Q8 weight reads in dense projections and hyper-connections. The recurrent
kernel keeps both steps in one dispatch. It saves the state after the first row in Poly's
existing rollback buffer. A rejected proposal can then be replaced without replaying the prefix.
At attention tile boundaries each row uses the reduction order of its single-token position.

The [paired measurements](qwen4-metal-mtp.csv) use AtomicChat AD-Q4_K_M-Compact on an M4 Max
with 48 GiB. The comparison build was `ab03575dd`. The new MTP medians were 98.47, 93.29,
93.96 and 101.74 confirmed tokens/s after 43, 256, 2048 and 8192 input tokens. All three
runs per input reproduced the greedy IDs of the corresponding no-MTP control. A checkpoint
probe also reproduced the next logits exactly after rejecting a token and restoring state.
These checks cover the measured prompts only. The runs were sequential and throughput
varied, especially on short inputs. The comparison includes extending optional polling to MTP.

For this benchmark only, the expert split was held fixed and all expert calls ran on the GPU.
With MTP the expert cache was 19.9 GiB, versus 19.1 GiB without it. The 8192-token case
allocated KV up front because a frozen cache could not release memory for KV growth.
Keep the freeze variable unset for normal use. Under memory pressure a live resize can
refill the entire expert cache and pause generation. In one separate pressure test,
two resizes coincided with a 56-second decode of 16 tokens.

With MTP, growing KV and a 64-token prompt batch, the live resize test evicted all
10496 experts. Poly automatically refilled 6365 slots. A hybrid request reused 8191
tokens and ran 2726 of 11272 expert calls on the CPU. After releasing the reserve,
the cache grew from 4005 slots to 10496. The original 16-token continuation matched.
The adaptive drafter offered no guesses on that last short replay. The separate
checkpoint probe explicitly exercises rejection. Recovery depends on available RAM.
With a 256-token prompt batch one run recovered only 10359 slots within eight requests.

Run each mode separately with fresh output files. The benchmark checks GPU expert counts.

```sh
for mode in poly mtp; do
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --sizes 43 256 2048 --out "$mode-short.jsonl"
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --poly-kv-whole --sizes 8192 --out "$mode-long.jsonl"
done
```

For the checkpoint probe, append `--kv-whole` to allocate KV at startup and use 256-token
prompt chunks. For the live resize check, append `--mtp` to `qwen4_resize.py`'s arguments.

### Incremental Metal expert cache (opt-in)

For Qwen4 in balanced mode, run the rebuilt Poly binary with

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --qwen4-mtp --window 2 --ple-io mmap --prompt-batch 64
```

`--qwen4-metal-fast` enables incremental buffers and spin polling for this
engine. It ignores `STRATA_FREEZE_EXPERTS` and `STRATA_GPU_EXPERTS` so Poly
can resize the cache. It requires the default balanced memory policy and
Metal optimizations. MTP, KV format and prompt batch size remain separate.

Polling uses CPU time. To choose the two options independently, omit the
flag and set `STRATA_POLY_QWEN4_METAL_PIECES=1` for incremental buffers or
`STRATA_POLY_QWEN4_SPIN=1` for polling. Without the flag, leave both expert
overrides unset for live resizing. For older benchmark scripts that launch
the binary without the flag, set both options in their environment.

Poly keeps experts in separate buffers of roughly 256 MiB. On shrink it moves still
wanted slots out of retiring buffers and releases those buffers. Growth reads missing
weights and can still pause a request. When the draft layer has a distinct slot size,
Poly can keep all 40 main layers on the fast GPU path while some draft experts run on CPU.
For host pressure alone, shrinking starts below 3.5 GiB available and targets 4 GiB.
This spends up to 512 MiB of the usual margin to avoid repeated small resizes. GPU
reserves and peak checks for growing KV still apply.

Development measurements on M4 Max, 48 GiB, warm greedy decode, 43 input and 128
output tokens, live resizing enabled. Rates are median streamed tokens/s. TTFT is
the median time to first token with MTP. The runs include the kernel changes and
polling. Memory pressure and the fraction of guesses accepted affect the result.

| AtomicChat weights | Previous MTP | New without MTP | New MTP | TTFT (ms) | Runs per new mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| AD-Q4_K_M-Compact | 60.8 | — | 113.5 | 246 | 5 |
| IQ3_S | 108.0 | 80.7 | 111.2 | 239 | 3 |
| IQ2_XS | 72.4 | 70.1 | 88.8 | 235 | 3 |

All five Compact runs (112.45 to 114.53) matched the previous greedy control.
Separate single runs with 256 and 2048 input tokens reported 99.8 and 79.6 tokens/s
inside the engine. The short result does not predict sustained long-context speed.

IQ3 reuses indexed expert products with fused routing and residual addition. IQ2
uses direct Q5_K projections and shares Q6_K unpacking across the two verification
rows. IQ timings precede the final cache budget changes. Within each IQ format the
new greedy IDs matched with and without MTP on this prompt. Both differed from the
old arithmetic path. These checks do not measure model quality.

In a Compact pressure probe a small shrink took 31 ms. A larger shrink from 10336
to 5530 slots took 517 ms with no weight reload. Hybrid decode fell to 14.3 tokens/s.
Restoring 10496 slots from 6017 took 5.04 seconds.

On the final build the growing-KV check shrank the cache from 10496 to 5928 slots
in 499 ms. It exercised CPU and GPU experts, recovered all slots, reused 8191 prompt
tokens and reproduced all 16 continuation IDs. Run it with the same environment
and 8192 input IDs.

```sh
python3 tools/bench/qwen4_resize.py "$POLY" "$GGUF" "$IDS" --mtp
```

### IQ2_XS fused experts on Metal

The same pieces switch now enables direct IQ2 expert products when the trunk fits.
The router runs alongside the Q6_K shared gate and up projections. Routed gate and
up read the same activation and use Poly's current slot pointers. Down reads the
result directly. Partial trunk placement still uses the ordinary hybrid path.

On the 48 GiB M4 Max, three runs of the same 43-token prompt generated 128 greedy
tokens each, with no prefix reuse. Median streamed rates and time to first token were

* Poly without MTP, 90.16 tokens/s and 227 ms (previous rate 70.10).
* Poly with MTP, 108.21 tokens/s and 234 ms (previous rate 88.76).
* Strata without MTP, 104.38 tokens/s and 257 ms, using its mapped GGUF window.

These are short requests. The engines use different attention and weight access
paths. All six new Poly replies matched each other. The first difference from the
previous Poly reply was token 40. The fused path skips intermediate quantization.
The two expert format pairs matched the ggml reference within 0.000001 in the
Metal parity test. This does not establish equivalent model quality.

With MTP, increasing the reserve to 31000 MiB cut the cache from 10496 to 3935
slots in 217 ms. Hybrid decode ran at 15.2 tokens/s in that request. Releasing the
reserve restored full placement in about 3.85 seconds. Both requests reused 257
tokens and reproduced the original 16-token continuation.

### Single-token IQ2_XS decode on Metal

For the IQ2_XS GGUF, run

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --no-draft --window 1 --lookup 0 --ple-io mmap --kv fp16 --max-context 9216
```

The single-row Q6_K kernel reads adjacent packed bytes together. Sixteen lanes
share a block. The IQ products apply signs four bytes at a time. The 256-expert
router selects eight IDs with SIMD reductions, breaking ties by lower ID.
The Q5_K down projection uses 128 threads per row. No weight conversion or
additional resident copy is needed.

For a fully resident IQ2 trunk without a draft, Poly submits work after layers
0, 3, 11 and 23 (zero based). The GPU can start while the CPU encodes later
layers. Submitting does not wait for completion. Partial trunk placement still
uses the ordinary hybrid schedule. Strata's Metal window maps the GGUF directly
and converts hyper-connection matrices to Q8_0 on this model. Poly keeps the
original Q5_K layer matrices, FP16 KV and movable expert slots.

On M4 Max with 48 GiB, the same 43 input and 128 greedy output tokens, no prompt
reuse, the previous Poly median was 90.16 tokens/s. During development, submitting
every four layers reached 104.31. Four early submissions reached 106.46 across
five runs. Strata reached 104.38 across three runs with its mapped window and zero
draft proposals. The ranges overlap. These short runs do not establish a lead.

The final five runs gave 105.38 tokens/s (98.99 to 105.89) and median TTFT
227.6 ms. Strata TTFT was 257.4 ms. In a separate three-run MTP check with a
64-token prompt batch Poly reached 105.49 tokens/s. All eight Poly continuations
matched the previous Poly control. Strata first differed at token 47. Numerical
tests covered the IQ products, Q5_K mixing, Q6_K projections and tied router
scores. Matching this prompt does not guarantee identical outputs elsewhere.

With a 31000 MiB reserve, Poly shrank from 10240 to 3120 slots in 211 ms. The
hybrid request ran at 12.2 tokens/s. Releasing the reserve restored full placement
in 4.06 seconds. Both requests reused 257 prompt tokens and reproduced the same
16-token continuation. The pressure check used the four-submission development
build before the final router bounds guard and launch-size cleanup.

### Paired IQ2_XS verification on Metal

For one proposal per check with the IQ2_XS file, run

```sh
"$POLY" --model "$GGUF" --serve --qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0 --ple-io mmap --kv fp16 --max-context 9216 --prompt-batch 64
```

Strata's Metal window reuses weights across verification rows. Poly now shares
Q6_K unpacking with the single-row layout, reads each Q5_K hyper-connection
block once per pair, and evaluates the router and shared Q6_K expert for both
rows together. The four early submissions also run during verification when
the trunk fits. Poly still selects which experts to keep and handles rejected
proposals with its existing snapshots. No second weight copy is required.

On M4 Max with 48 GiB, the 43-token prompt and 128 greedy output tokens gave
131.38 streamed tokens/s with MTP (median of five, range 129.89 to 132.51).
Median time to first token was 227 ms. The earlier MTP median was 105.49.
Q6_K and early submission together reached 122.55 during development. Adding
paired Q5_K reached 128.96. Moving the draft router to a GPU slot table gave
128.25, so the final build keeps the usual draft routing and eviction path.

Without MTP the same build gave 104.77 tokens/s and 223 ms (three runs).
All eight short replies matched. The Metal parity cases compare both Q5_K and
Q6_K verification rows with separate single-token launches at zero tolerance.
The shared router, shared expert and Q8_0 path were also
checked against numerical references.

For the 2048-token prompt in cases(), engine decode over 256 output tokens
was 99.6 tokens/s without MTP. With MTP it was 120.6 in a fresh process and
91.1 in one run after a resize. In a separate same-process control with no
prefix reuse or parked conversations, MTP gave 120.9 before eviction, 121.3
after full recovery and 121.0 on the next request. All continuations matched.
Prompt processing took 8.0 seconds before eviction and 12.6 seconds on both
later requests. This run predates the slot regrouping below.

With MTP, raising the reserve to 31000 MiB released 6495 of 10496 slots in
250 ms. The hybrid request ran at 13.3 tokens/s. Releasing the reserve restored
all slots in 3.86 seconds. Both requests reused 257 prompt tokens and produced
the same 16 tokens as the full-cache control.

### Joining accepted MTP steps on Metal

Use the same `--qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0` options.
For greedy generation the GPU can pick the verified tokens. When both tokens
are accepted, the draft already has the first KV row. Poly can write the
remaining row and start the next prediction together. Only the last row needs
the draft experts and vocabulary projection. A committed row with no prediction
only updates the index and KV. Two verification rows also share router weights
and Q8 shared expert reads where the weight layout permits.

CUDA replays a graph for short contexts. Metal submits the current positions
directly, including sparse attention. A pair crossing the sparse cutoff, a KV
allocation boundary or a partial expert cache uses separate steps. Rejection
keeps the ordinary recurrent snapshot rollback. The draft's indirect table
is rebuilt from the current 256 slots after a resize. No extra expert weights
are pinned. Set `STRATA_POLY_QWEN4_TRACE=1` to log table refreshes and the first
joined position in each attention regime.

On M4 Max with 48 GiB, these are development medians against the published
`77b5068f3` build. Each mode used five greedy 43-to-128 requests, an intervening
two-token input, FP16 KV, mmap PLE, context 9216, prompt batch 64, polling and
incremental placement. Decode uses the streamed interval after the first token.
The short runs preceded the extension to sparse positions. All 128 output IDs
matched the reference in every run for the same quant.

| AtomicChat GGUF | Previous tokens/s | Joined tokens/s | Previous TTFT (ms) | Joined TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XS | 121.94 | 128.21 | 234.6 | 229.9 |
| IQ3_S | 109.86 | 116.66 | 237.1 | 233.7 |
| Q4_K_M-Compact | 114.97 | 119.13 | 241.6 | 246.8 |

Timing varies between runs. An earlier IQ2 build reached 131.38 on the same
machine. A separate trial grouping matching IQ2 expert IDs across both rows
gave 128.62 versus 128.21, too close to justify the additional kernels.

To compare rollback and the transition to sparse attention, use a reference
binary that accepts the same flags. The check requires full GPU placement.

```sh
python3 tools/bench/qwen4_joined.py "$REFERENCE" "$POLY" "$GGUF" "$PACK/tokenizer"
```

On Compact the 2048-token check joined at positions 2049 and 2054,
accepted 106 of 143 proposals and matched all 256 reference output IDs.
Streamed decode was 76.0 on the reference and 98.8 tokens/s on the new
build. This was one run per build and includes warmup effects. The earlier
warm Compact run below already reached 99.5, so this check establishes
correctness across the cutoff rather than a sustained speedup.

The separate 8192-token Compact resize check fell back to mixed CPU/GPU
placement, recovered all 10496 slots, joined at position 8194 and reused
8191 prompt tokens. All 16 continuation IDs matched after restoration.

### Metal prefill after the expert cache grows

With the pieces switch above, growth now puts experts of the same layer and
slot size back together. Scattered slots split the prompt matrix products
into many small runs even after every expert fits again. Poly moves resident
weights inside the allocated buffers and reads only missing weights. This
adds copy work during growth and temporarily needs one expert of host scratch
plus slot metadata. The reserve, eviction policy and decode kernels are unchanged.

On M4 Max with 48 GiB, use both switches above, balanced placement, MTP window
2, lookup off, mmap PLE, FP16 KV, context 9216, prompt batch 64 and conversation
cache off. In one process per quant, request a reserve of 31000, 28000 or
26000 MiB respectively, generate eight tokens with mixed CPU/GPU placement,
then release the reserve and wait for all 10496 slots. The final resize took
4.27, 6.26 and 8.11 seconds respectively, outside the rates below.

Engine tokens/s, greedy, no prompt reuse. Each triple is before eviction,
after recovery and on repeat. Long requests use 2048 input and 256 output
tokens once per phase. Short decode uses the median of three 43-to-128
requests before and after. Short requests also warm the restored cache.

| AtomicChat quant | Previous recovered prefill | Prefill | Long decode | Short decode |
| --- | ---: | --- | --- | --- |
| IQ2_XS | 162.0 | 242.3 / 258.7 / 259.3 | 92.0 / 119.3 / 121.3 | 134.1 / 131.7 |
| IQ3_S | 161.7 | 238.6 / 254.1 / 254.4 | 78.3 / 100.3 / 100.9 | 114.6 / 113.5 |
| Q4_K_M-Compact | 153.2 | 234.0 / 248.8 / 248.4 | 77.2 / 97.7 / 99.5 | 115.9 / 113.5 |

All 256 IDs matched the earlier build in each quant and phase. Warmup and
draft acceptance can affect decode. These runs cover full recovery with MTP.
They do not predict throughput while weights still spill to CPU.

The separate Compact resize check above also passed with MTP. It shrank to
5928 slots, used both CPU and GPU, regrouped weights over three growth steps,
recovered all slots and reused 8191 prompt tokens with all 16 output IDs intact.

### Comparing KV formats on Metal

The sparse prompt and MTP kernels read the codes and scales directly.
Poly still grows the buffers on demand and can evict and reload experts.
In the Compact Q8_0 resize check on the 48 GiB M4 Max, Poly shrank from
10496 to 6119 slots, served a hybrid request, recovered all slots, reused
8191 prompt tokens and reproduced all 16 output IDs. To exercise this path,
add `--kv q8_0` to the `qwen4_resize.py --mtp` invocation above.

For the speed comparison, run each format sequentially on each GGUF.

```sh
python3 tools/bench/qwen4_kv.py "$POLY" "$GGUF" "$PACK/tokenizer" fp16
python3 tools/bench/qwen4_kv.py "$POLY" "$GGUF" "$PACK/tokenizer" q8_0
```

The script enables the pieces and polling options, MTP window 2, mmap PLE,
prompt batch 64 and context 33792. Each process warms up and reads 2048,
8192 and 32768 tokens without prefix reuse, once each. It requests 256
greedy output tokens and checks that all expert calls run on GPU. Prefill
uses engine time. Time to first token and decode use streamed token times.
The latter excludes the first token. The JSON lines include generated IDs,
input hashes and draft counts. Single runs can vary with GPU load and text.

## Reproducing the measurements

Run `tools/bench/qwen4_metal.py` once per engine and quantization, sequentially. Give it the
executable, GGUF, Strata pack containing the tokenizer and an output JSONL path. The Strata run
also needs a neutral 40 by 256 expert profile. Example from the repository root

```sh
python3 tools/bench/qwen4_metal.py poly --exe "$POLY" --model "$GGUF" --pack "$PACK" --out poly.jsonl
python3 tools/bench/qwen4_metal.py mtp --exe "$POLY" --model "$GGUF" --pack "$PACK" --out mtp.jsonl
python3 tools/bench/qwen4_metal.py strata --exe "$STRATA" --model "$GGUF" --pack "$PACK" --profile "$PROFILE" --out strata.jsonl
python3 tools/bench/qwen4_metal.py llama --exe "$LLAMA_SERVER" --model "$GGUF" --pack "$PACK" --out llama.jsonl
python3 tools/bench/qwen4_summary.py poly.jsonl mtp.jsonl strata.jsonl llama.jsonl
```

All four runs use the same input token IDs, greedy decoding, thinking off, 9216 context positions
and no prompt reuse. The script warms each process, then takes three samples per input. Decode
counts confirmed output tokens after the first, divided by elapsed time between first and last
streamed tokens. llama.cpp can group UTF-8 pieces, so its final prediction count supplies the
numerator. Prefill uses each engine's reported time. TTFT includes request handling. Load time
includes startup and depends on the OS file cache. RSS is sampled process memory and can miss
Metal allocations. Swap and free memory are machine-wide. Tokens per step are inferred from
the number of accepted single-token guesses. See [the measured medians](qwen4-metal.csv).

For a forced-history comparison, build the Poly target with CMake Unix Makefiles and build
llama.cpp with shared libraries. Run `tools/bench/build_qwen4_probe.py POLY_BUILD LLAMA_SRC LLAMA_BUILD`.
Both probes take a GGUF, a file of 8192 space-separated IDs and an output path. Use the last input
from `cases()` in the benchmark. Compare the outputs with Strata's `--dump-logits FILE --logits-stride
1026 --max-new 1` on those IDs using `tools/bench/qwen4_compare.py`. Each line gives the sample
index, both top IDs, top-ten overlap and KL divergence in nats. The Poly probe also restores a
checkpoint after rejecting a token that completed an attention group.
