# Exact format repacking (foundation)

This page records the first foundation of item 4 of the more-models plan: read more checkpoint formats and preserve
their numbers. It covers the quantization contract and the GGUF header reader; actual weight decode/repack
kernels and loader integration follow later.

## Principles

- A source format is accepted only when it has an **exact route** to an internal kernel layout. No supported
  checkpoint is silently dequantized and requantized.
- A lossy conversion is a separate, explicit opt-in path and must be reported.
- The loader resolves format and exactness from headers/config before reading any weight payload.
- Unsupported formats/types are rejected with the tensor/type name and the missing capability.

## Quantization contract (`quantization_config`)

`src/mqb/loader/quant_format.h/.cc` parses `quantization_config` from the checkpoint `config.json` (or
`text_config.quantization_config`). The result (`QuantConfig`) records method, bits, group size, symmetry,
`desc_act`, packing format, notes/errors and `exact_route`.

Current behavior:

| `quant_method` | Recognized | Exact route now | Notes |
|---|---|---|---|
| absent | yes (`none`) | yes | inferred plain/quant layout comes from tensor headers |
| `gptq` | yes | yes when `bits` ∈ {3,4,8}, group ∈ {64,128}, `sym` not false, `desc_act` not true, packing `gptq`/`auto_gptq`/absent | otherwise `exact_route=false` with the reason |
| `auto-round` | yes | same, packing must be absent or `auto_round:auto_gptq` | |
| `awq` | yes | no | adapter/kernel planned; inspection marks qweight roles non-exact |
| `compressed-tensors` | yes | no | adapter planned |
| `fp8` / `float8` | yes | no | no FP8 compute path on this build |
| anything else | no | no | error naming the method |

Malformed field types (non-integer bits/group, non-boolean sym/desc_act, non-string method/packing) are errors and
disable the exact route.

Inspection (`b70-inspect`) parses this contract, reports it in text/JSON, adds notes to warnings and errors, and
marks every detected quantized role (`gptq`/`fractional_int4` header group) as having no exact route when the
contract is not exact. If a quantized checkpoint has no `quantization_config`, inspection warns that the layout
was inferred from tensor suffixes.

## GGUF header reader

`src/mqb/loader/gguf.h/.cc` parses GGUF v2/v3 headers from memory or a mapped file (`read_gguf_header`):

- magic/version, tensor and metadata counts, alignment (`general.alignment`, default 32, power-of-two up to 1 MiB);
- every metadata value type: UINT8/16/32/64, INT8/16/32/64, FLOAT32/64, BOOL, STRING, nested ARRAY with depth limit
  and count/string bounds checks;
- tensor table: name, dimensions, element count overflow check, ggml type id, data offset;
- known ggml tensor types with block size and bytes per block (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1,
  Q2_K..Q8_K, IQ1/IQ2/IQ3/IQ4 variants, I8/I16/I32/I64/F64);
- exact route classification:
  - `plain-exact`: F32, F16, BF16 values can be read without arithmetic change;
  - `needs-native-block`: known quantized types require an exact block descriptor and kernel (no requantization);
  - `unsupported`: unknown tensor type id; header still parses, byte size is marked unknown;
- bounds checks: data offset, tensor data end, duplicate metadata keys/tensor names, zero dimensions, rank limit,
  impossible array counts, bad BOOL bytes, unknown metadata types; errors include the byte offset.

The reader does not allocate weight-sized buffers or decode numbers yet. It records the exact source type's
block arithmetic so later kernels/repack descriptors can implement or check it.

### CLI

```
b70-inspect --gguf FILE [--descriptor FILE] [--json]
b70-inspect --suggest --gguf FILE
```

Prints version, counts, alignment/data offset, architecture, metadata summary, tensors by type, route counts and
each tensor's dimensions/type/byte size/route. `--json` emits the same summary with per-tensor entries. `--suggest --gguf FILE` emits a commented descriptor
draft inferred from GGUF metadata and tensor names (see `docs/22-model-descriptors.md`). With
`--descriptor FILE`, the GGUF tensor table is mapped to descriptor roles: plain F32/F16/BF16 types are `plain`
exact, quantized GGUF types are `gguf_block` non-exact with a warning until native device/prepack routes exist,
and missing/unknown/skipped coverage is reported in text or JSON.

## Exact reference decoders (first types)

`src/mqb/loader/gguf_decode.h/.cc` decodes common GGUF types from raw blocks into canonical fp32 values with the
source block arithmetic, without changing or requantizing weights:

| id | type | block | bytes | arithmetic / block layout |
|---:|---|---:|---:|---|
| 0 | F32 | 1 | 4 | little-endian fp32 |
| 1 | F16 | 1 | 2 | IEEE half to fp32 (including subnormals) |
| 30 | BF16 | 1 | 2 | bf16 high 16 bits of fp32 |
| 8 | Q8_0 | 32 | 34 | half `d`, 32 signed int8 → `d * q` |
| 2 | Q4_0 | 32 | 18 | half `d`, 16 packed nibbles → low 16 then high 16, `d * (q - 8)` |
| 3 | Q4_1 | 32 | 20 | half `d`, half `m`, packed nibbles → `d * q + m` |
| 6 | Q5_0 | 32 | 22 | half `d`, 32 qh bits (5th bit), packed nibbles → `d * (q - 16)` |
| 7 | Q5_1 | 32 | 24 | half `d`, half `m`, 32 qh bits, packed nibbles → `d * q + m` |
| 10 | Q2_K | 256 | 84 | `scales[16]`, `qs[64]`, half `d`, half `dmin`; 4-bit scale/min per 16 inputs, 2-bit quants → `d*sc*q - dmin*m` |
| 11 | Q3_K | 256 | 110 | `hmask[32]`, `qs[64]`, `scales[12]`, half `d`; 6-bit scales unpacked into 16 signed bytes (minus 32), 2-bit quants plus hmask high bit → `d*sc*q` |
| 12 | Q4_K | 256 | 144 | half `d`, half `dmin`, `scales[12]`, `qs[128]`; 6-bit scale/min per 32 inputs (packed `get_scale_min_k4`), 4-bit quants → `d*sc*q - dmin*m` |
| 13 | Q5_K | 256 | 176 | `d`/`dmin`/`scales` as Q4_K, `qh[32]` high-bit mask, `qs[128]`; 5-bit quants → `d*sc*q - dmin*m` |
| 14 | Q6_K | 256 | 210 | `ql[128]`, `qh[64]` (2 high bits), `scales[16]` signed, half `d`; 6-bit quants → `d*sc*(q-32)` |
| 15 | Q8_K | 256 | 292 | float `d`, int8 `qs[256]`, int16 `bsums[16]` → `d*q` (bsums ignored for dequant) |
| 20 | IQ4_NL | 32 | 18 | half `d`, 16 packed nibble codes → `d * kvalues_iq4nl[code]` (low 16 values then high 16) |
| 23 | IQ4_XS | 256 | 136 | half `d`, `scales_h` u16, `scales_l[4]`, `qs[128]`; 6-bit signed scale per 32 inputs (minus 32), 4-bit non-linear codes via `kvalues_iq4nl` |

API:
- `decode_gguf_blocks_f32(type_id, data, size, elements)` — raw blocks → fp32;
- `decode_gguf_tensor_f32(header, file_bytes, file_size, tensor)` — validates header/tensor bounds and decodes;
- `gguf_reference_decoder_supported(type_id)` / `gguf_decode_type_name(type_id)`.

Errors are explicit: unsupported type ids (e.g. IQ2/IQ3/IQ1 families which need their lookup tables), element
counts not a multiple of the block size, and truncated data throw; no fallback conversion is attempted.

`gguf_decode_test` covers each type with hand-built blocks (including f16 subnormals, Q4/Q5 high-bit handling,
Q2_K/Q3_K signed scale unpacking, Q4_K/Q5_K packed scale/min indices, Q6_K high-bit/scales layout, Q8_K float
delta, bounds and malformed cases).

## Tests

- `gguf_test`: type table/route classification, parsed metadata arrays/scalars, tensor bytes/elements/route,
  alignment, unknown type handling, file mmap path; negative cases for magic/version/truncation/duplicate
  keys/zero dim/data past EOF/alignment/array count.
- `quant_format_test`: contract parsing for every method, valid/invalid GPTQ/AutoRound, asymmetric/desc_act/group
  rejection, unknown/malformed configs; inspect integration with an AWQ config + qweight/scales snapshot proving
  non-exact roles are reported and JSON includes the contract.

## Not yet implemented (next steps for item 4)

- GGUF metadata/tensor-name → descriptor role mapping and tokenizer/architecture bridge;
- exact device/kernel paths and prepacked layouts for the decoded types (plain, Q4/Q5/Q8_0, Q2_K..Q8_K, IQ4_NL/IQ4_XS);
  IQ2/IQ3/IQ1 families (lookup-table grids) next;
- AWQ zero-point/order adapter, compressed-tensors groups, AutoGPTQ `desc_act` graph-level permutation;
- loader table/line integration, exactness manifest, streaming repack, weights-cache key and sampled readback;
- explicit opt-in lossy requantization path, separate from exact routes.
