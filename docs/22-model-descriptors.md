# Declarative model descriptors

A descriptor describes a model's identity, dimensions, layer stack and tensor-role mapping as data. It is the
foundation for adding models without a dedicated C++ plug-in where the architecture is built from existing blocks
(`src/model/descriptor/`). This page documents schema `b70.model-descriptor.v1` and the `b70-inspect` tool.

A descriptor is not yet a plug-in: existing models remain on their C++ families. `b70-inspect` reads a descriptor
and a checkpoint's **headers only** — no card, no tokenizer and no weight payload — and reports whether the
checkpoint matches the descriptor before any load.

## File format

JSON with `//` line comments and `/* ... */` block comments, no trailing commas. Unknown keys are errors.
The source file and field path are included in every error.

```jsonc
{
  "schema": "b70.model-descriptor.v1",
  "identity": {
    "name": "Example-7B",
    "model_type": "example",                 // checked against config.json
    "architectures": ["ExampleForCausalLM"], // checked against architectures[0]
    "chat_format": "qwen_xml",               // optional
    "context_length": 32768                  // optional; mismatch is a warning
  },
  "dimensions": {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "vocab_size": 32000,
    "num_attention_heads": 32,               // optional
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 14336,
    "num_experts": 0,                        // MoE fields optional
    "experts_per_token": 0,
    "shared_experts": 0
  },
  "layer_stack": [
    { "kind": "attention", "block": "gqa", "count": 32 }   // counts must sum to num_hidden_layers
  ],
  "attention": {                              // optional architecture summary
    "kind": "gqa",
    "rope": { "kind": "full", "dim": 128, "theta": 10000 }, // optional "sections" for mRoPE
    "qk_norm": false,
    "sliding_window": 0
  },
  "mlp": { "kind": "swiglu", "bias": false },
  "media": { "image": false, "audio": false },
  "roles": [
    { "role": "embedding", "pattern": "model.embed_tokens",
      "shape": ["vocab_size", "hidden_size"] },
    { "role": "layer.{layer}.input_layernorm", "pattern": "model.layers.{layer}.input_layernorm",
      "shape": ["hidden_size"] },
    { "role": "layer.{layer}.self_attn.q_proj", "pattern": "model.layers.{layer}.self_attn.q_proj" },
    { "role": "lm_head", "pattern": "lm_head", "shape": ["vocab_size", "hidden_size"] },
    { "role": "optional_probe", "pattern": "probe", "required": false }
  ],
  "skip": [
    { "pattern": "mtp", "reason": "MTP head not consumed by this model" },
    { "pattern": "model.visual", "reason": "vision tower, represented separately" }
  ]
}
```

### Fields and checks

- **identity:** `name`, `model_type`, non-empty `architectures` are required. `model_type` and `architectures[0]`
  must agree with the checkpoint's `config.json`. `context_length` and `max_position_embeddings` (or `n_ctx` / `seq_length`)
  produce a warning when they differ.
- **dimensions:** `hidden_size`, `num_hidden_layers`, `vocab_size` are required and positive; optional fields must be
  positive when present. The checkpoint's `hidden_size`/`dim`, `num_hidden_layers`/`n_layers`, `vocab_size`,
  attention head counts, `head_dim`, `intermediate_size`, expert counts and `top_k` are compared. A required
  field missing from `config.json` is an error; an optional field missing from the config is a warning for fields
  the descriptor declares.
- **layer_stack:** non-empty array of segments `{kind, block?, count}`; every count is positive and the sum must
  equal `num_hidden_layers`.
- **attention:** optional; `kind`, `rope.kind`, `rope.dim` and `rope.theta` are required when present. `sections`
  is optional (mRoPE). The schema records the architecture; it does not yet select kernels.
- **mlp / media:** optional descriptors of the MLP and media capabilities; booleans default false.
- **roles:** one rule per role. Each rule has `role`, `pattern`, optional `required` (default true) and optional
  `shape`. `{layer}` is the only placeholder: if either `role` or `pattern` contains it, both must, and it expands
  to 0 .. `num_hidden_layers - 1`.
- **shape:** plain tensor only; a list of dimension names from `dimensions` or positive integer literals. Checked
  against the main tensor's shape after matching. Shape constraints on quantized roles are an error.

### Tensor matching and companions

A role's pattern matches a tensor when the tensor name equals the expanded pattern, or is the expanded pattern
followed by a known suffix:

```
.weight_packed .weight_scale .weight_offset .weight_scale_inv .input_scale .output_scale
.qweight .scales .qzeros .g_idx .k_scale .v_scale .weight .bias
```

Only one pattern may match a tensor; an ambiguous match is an error. Skip patterns match a whole subtree:
the exact pattern or any name beginning with `pattern + "."`. A tensor neither mapped nor skipped is reported as
unknown.

Companion tensors are grouped under their role's base pattern:

| Group contents | Encoding | Required / checked |
|---|---|---|
| `.qweight` | `gptq` | `.scales` required; `.qweight` I32; `.scales` F16 (F32 warns); `.qzeros`/`.g_idx` I32 when present; `.bias` allowed |
| `.weight_packed` | `fractional_int4` | `.weight_scale` and `.weight_offset` required; `.bias` allowed |
| `.weight` (or exact tensor name) | `plain` | BF16, F16, F32, F64, I8/16/32/64, U8/16/32/64; `.bias` allowed; other dtypes (e.g. FP8) reported as unsupported with no exact route |
| only `.bias` | `plain` | bias-only parameter |
| no main tensor, or mixed main tensors | `unsupported` | reported as an error |

All four GPTQ companions are kept in the binding's tensor map; `.qzeros` and `.g_idx` are checked but remain
loader-side data checks. The current mapping classifies the quantized family from tensor names; future format
adapters (item 4) will add the `quantization_config` validation that distinguishes GPTQ/AWQ/compressed-tensors.

## Inspection tool

```
b70-inspect --descriptor model.jsonc SNAPSHOT [--json]
```

`SNAPSHOT` is a local directory or an `<org>/<name>` id in the HF cache. The tool resolves the snapshot, checks
the descriptor against `config.json`, reads safetensors headers through the existing loader (`SafetensorsSet`),
runs the mapping, and prints either a human report or stable JSON (`--json`). Exit status is 0 only if config and
mapping are clean.

The report includes:
- descriptor identity and layer stack;
- tensor counts (mapped/skipped/unknown) and role counts by encoding;
- every role binding with expanded pattern, encoding/detail, dtype, shape and all matched tensor names;
- missing required roles, unknown tensors, skipped tensors with reasons, config errors, mapping errors and warnings;
- a final `result: OK` / `FAILED` line with non-exact role count.

## Descriptor draft inference

```
b70-inspect --suggest SNAPSHOT
```

Reads `config.json` and safetensors headers and prints a commented JSONC descriptor draft plus warnings on stderr:

- identity/dimensions from the checkpoint config (missing `model_type`/`architectures` become visible warnings and
  placeholders);
- `layer_stack` inferred from per-layer tensor names (`self_attn` → attention, `linear_attn`/`delta_attn`/`gdn` →
  linear attention; any layer without such names stays `kind: "unverified"` with a warning);
- roles inferred for embedding/lm_head/final norm, per-layer tensors grouped by their rest path (layers missing a
  rest path are marked `required: false` with a warning), and remaining tensors as fixed base-path roles;
- simple plain-tensor shape checks added where the header shape matches `[vocab, hidden]`, `[hidden]` norms etc;
- known tower/auxiliary subtrees (`model.visual`, `vision_tower`, `mtp`, `drafter`, `audio_tower`,
  `multi_modal_projector`, …) proposed as skip rules with a reason;
- the rendered draft is parsed back through the schema before being returned, so a generated draft is always
  syntactically and structurally valid.

`b70-inspect --suggest --gguf FILE` builds the same draft from a GGUF header: identity from
`general.architecture`/`general.name`, dimensions from `{arch}.block_count`, `embedding_length`, `context_length`,
attention head counts, `feed_forward_length`, `expert_count`/`expert_used_count`, and vocab from the
`tokenizer.ggml.tokens` array length; roles from GGUF tensor bases (`token_embd`, `output`, `output_norm`,
`blk.{layer}.*`); auxiliary subtrees `v`, `visual`, `vision`, `mm`, `mmproj`, `audio`, `mtp` skipped. No shapes are
checked for GGUF tensors yet.

A GGUF draft can be verified against the same file with `b70-inspect --gguf FILE --descriptor DRAFT`:
GGUF tensor headers are injected into the same role mapper; GGUF plain F32/F16/BF16 types map as `plain`, and
quantized GGUF types map as `gguf_block` with `exact_route=false` and a warning until native device/prepack
kernels exist.

The draft is a starting point: it names every header tensor it saw (mapped or explicitly skipped) and surfaces
ambiguity in warnings; review the comments before using it. It does not infer attention/MLP settings, chat format,
drafters, or block-specific kernel requirements yet.

## Current implementation status and next steps

Implemented in `src/model/descriptor/` and `src/cli/inspect_main.cc`, tested by `model_descriptor_test`:
- schema v1 parsing, JSONC comments, strict unknown keys and dimension/stack/role validation;
- tensor-role mapping with `{layer}` expansion, companion grouping, shape checks, unknown/skip reporting;
- config agreement checks and text/JSON inspection reports;
- `b70-inspect` tool.

Not yet done (kept in the wider more-models plan):
- wiring descriptors into `model::ModelFamily` / runtime loading and a generic dense family;
- inferring a descriptor draft from `config.json` and tensor headers;
- descriptor adapters for existing C++ families and a unified capability list;
- further tensor syntax for nested/variant families, multimodal taps and drafters;
- exact format routes from `quantization_config` (item 4) and resolved precision policy (item 5).
