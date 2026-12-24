# Qwen4 prompt performance on one RX 6800 XT

This experiment belongs to the fork. The DFlash2 top-16 fix in [Strata #11328](https://github.com/Niko1221/Strata/pull/11328) is tested separately. The performance runs use MTP and never call DFlash2.

## Scope

- [Dense W8A8](https://github.com/Niko1221/Strata/pull/7519) from Vop3p, including unixyo's GEMM and license.
- [Two-part QSA](https://github.com/Vop3p/Strata/tree/41633b1b8e98a2f25a2ce279bbfe1671ec10fd9b) for the non-pruned, single-request HIP prompt path with INT8 KV. Both prompt routes require explicit settings on this branch.
- [Windows graph submission](https://github.com/Niko1221/Strata/pull/11268) by Szilagyi-Sandor-Matyas, enabled in both arms. This comparison does not isolate its effect.

## Measurement

The same executable from `00400365893e7e89a3b734a3b154f833aa88f29d` runs four fresh processes in A1, B1, B2, A2 order. A uses the existing FP16 dense path and existing attention, B enables W8A8 and two-part QSA together. This is a local subset of the standard-v1 inputs sent over stdin. It excludes HTTP, tokenization and model loading. It is not a conforming standard-v1 suite.

Windows 11 build 26300, Ryzen 7 5700X, 32 GiB RAM, RX 6800 XT 16 GiB, driver 32.0.21045.35002. A background 3D app was open throughout. A separate CPU compile finished during the first process startup. A and B share a locally tuned gfx1030 rocBLAS 5.10.0.cd3e9b12c61-dirty table (40 rows, 25 explicit solutions). The learned expert profile and the table are local inputs. Results can vary with both.

Release q4_lite, HIP SDK 7.1, clang 21, `-O3 -DNDEBUG -std=c++20 --offload-arch=gfx1030`. Replayed the incremental Ninja compile and link commands for the affected translation units and reused unchanged objects. Executable SHA256 `0a46c90dbc4458d4eef8b27b58f27ff172254ff851e55c21441ba18dcb49acf1`.

## Results

| Prompt | A prefill | B prefill | Change | A decode | B decode |
|---|---:|---:|---:|---:|---:|
| 4K | 2021.8 | 2543.4 | +25.8% | 105.5 | 105.0 |
| 16K | 2168.2 | 2944.1 | +35.8% | 96.7 | 108.0 |

| Arm | Input | Prompt ms | Decode ms | Accepted / offered |
|---|---:|---:|---:|---:|
| A1 | 4064 | 2012.6 | 4684.3 | 286 / 402 |
| B1 | 4064 | 1601.9 | 4789.4 | 288 / 450 |
| B2 | 4064 | 1593.9 | 4970.5 | 277 / 462 |
| A2 | 4064 | 2007.5 | 5031.8 | 276 / 507 |
| A1 | 16358 | 7547.4 | 5334.6 | 263 / 446 |
| B1 | 16358 | 5561.4 | 4917.1 | 297 / 534 |
| B2 | 16358 | 5550.9 | 4575.9 | 303 / 438 |
| A2 | 16358 | 7541.7 | 5260.4 | 252 / 416 |

The rates are input tokens divided by prompt seconds and generated tokens divided by decode seconds from the engine's DONE lines. Aggregate numbers are arithmetic means of the two rates per arm. All four runs used fresh prompts with zero reused tokens. Warm-up is excluded. Sampled continuations differ. Small decode differences cannot be attributed to the prompt kernels from this run. No BF16 quality or lossless parity claim. Windows HIP gfx1030 was the only tested backend. Codex prepared this experiment and ran it on the contributor's machine.

## Reproduction

Use Qwen4-35B-A3B GSQ-RCO IQ3_XXS with the Q8_0 PLE file on SSD. The following invocation uses placeholders for local paths.

```text
strata.exe --serve --pack <pack> --native <trunk> --native-dense-gguf <trunk> --ple-gguf <ple> --expert-profile <profile> --prefill 8192 --vram-reserve-mib 512 --kv int8 --kv-resident 16384 --max-context 131072 --expert-cache auto --resident-experts --ple-io direct --no-prefill-borrow --prompt-cache 6 --mtp <mtp-rt-blk40> --mtp-q4 all --spec 4 --spec-min-p 0.5 --pcie-frac 0.25
```

With the installed Qwen4 tokenizer, render each request's messages using `ChatTemplate.render(messages, reasoning_effort="xhigh")` and encode with `parse_special=True`. Read `warmup.json`, `performance-prompt-4k-r1.json` and `performance-prompt-16k-r1.json` from `terminal/bench/prompts/standard-v1/requests` in that order. Wait for READY. Send one line per request and wait for DONE before sending the next. Use 128 for the warm-up and 512 for the others.

```text
GEN <limit> temperature=1.0 top_p=0.95 top_k=20 seed=1 <comma-separated IDs>
QUIT
```

Set `STRATA_DENSE_I8=0` and `STRATA_QSA_PROMPT_RDNA2=0` in A. In B set them to `1` and `2` respectively. The other explicit settings below are shared, including inherited tuning flags that may be inert on this revision.

```text
DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0
GPU_PINNED_MIN_XFER_SIZE=1048576
STRATA_ADAPT_OVERLAP=0
STRATA_ADAPT_OVERLAP_RESIDENT=0
STRATA_ARGMAX_ROWS=1
STRATA_B6_MMVQ_ROWS=1
STRATA_CONV_CACHE_GDSF=1
STRATA_DENSE_I8_F32O=1
STRATA_DENSE_I8_MIN_N=257
STRATA_DENSE_I8_QV2=1
STRATA_DENSE_I8_ROT=1
STRATA_DENSE_I8_ROT64=1
STRATA_DENSE_I8_ROT_BLOCK=512
STRATA_DENSE_I8_UPMIX=0
STRATA_EXPDEC=1
STRATA_EXPDEC_DOWN=1
STRATA_EXPDEC_DR=4
STRATA_EXPDEC_DRB=0
STRATA_EXPDEC_MINB=4
STRATA_EXPDEC_R=2
STRATA_GDN_HEAD=1
STRATA_GDN_NOY=1
STRATA_GDN_PP=2
STRATA_GFX103_DEFAULTS=0
STRATA_GR_RDNA=1
STRATA_HIP_PROMPT_F16=1
STRATA_I8_DEFER=1
STRATA_LFUSE=1
STRATA_MTP_SLIM=1
STRATA_MULTI_BLOCK_ARGMAX=1
STRATA_OWNED_PRICE=exact
STRATA_PF_FUSE_COMBINE_WRITE=1
STRATA_PF_FUSE_INJECT=1
STRATA_PLE_BATCH=1
STRATA_PLE_COMPACT=1
STRATA_PREFILL_CPU_SHARE=0
STRATA_PREFILL_EQUAL=0
STRATA_PREFILL_LAYER_MAJOR=0
STRATA_Q4_ARCH=1
STRATA_Q4_ARCH_EXACT=1
STRATA_Q6_PACKED=0
STRATA_QFUSE=1
STRATA_QSA_ROWS=1
STRATA_RAM_KEEP_GIB=2.5
STRATA_RESIDENT_HEADROOM_GIB=2.5
STRATA_ROCBLAS_TUNING=<gfx1030-rocblas510-table>
STRATA_ROUTE_WIN=1
STRATA_SH_STREAM=0
STRATA_SIDE_MIXER=0
STRATA_SPEC_ADAPT_EVERY=2
STRATA_SPEC_ADAPT_WARM=32
STRATA_VERIFY_ASYNC_LAUNCH=1
STRATA_ZERO_COPY_COMBINE=1
```
