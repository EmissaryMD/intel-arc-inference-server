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
b70-inspect --gguf FILE [--json]
```

Prints version, counts, alignment/data offset, architecture, metadata summary, tensors by type, route counts and
each tensor's dimensions/type/byte size/route. `--json` emits the same summary with per-tensor entries.

## Tests

- `gguf_test`: type table/route classification, parsed metadata arrays/scalars, tensor bytes/elements/route,
  alignment, unknown type handling, file mmap path; negative cases for magic/version/truncation/duplicate
  keys/zero dim/data past EOF/alignment/array count.
- `quant_format_test`: contract parsing for every method, valid/invalid GPTQ/AutoRound, asymmetric/desc_act/group
  rejection, unknown/malformed configs; inspect integration with an AWQ config + qweight/scales snapshot proving
  non-exact roles are reported and JSON includes the contract.

## Not yet implemented (next steps for item 4)

- GGUF metadata/tensor-name → descriptor role mapping and tokenizer/architecture bridge;
- exact decode/repack descriptors and kernels for priority block types (plain, Q8_0/Q4_0/Q4_1/Q5_* first; then
  Q4_K/Q5_K/Q6_K with exact scale/min metadata);
- AWQ zero-point/order adapter, compressed-tensors groups, AutoGPTQ `desc_act` graph-level permutation;
- loader table/line integration, exactness manifest, streaming repack, weights-cache key and sampled readback;
- explicit opt-in lossy requantization path, separate from exact routes.
