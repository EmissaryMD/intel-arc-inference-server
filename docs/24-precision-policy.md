# Mixed-precision role policy (foundation)

This page documents the item 5 foundation: semantic role classification, a JSONC precision policy, floor
checks and visible per-role resolution with `b70-inspect`. It is policy/planning data; kernels and the memory
planner do not consume the resolved policy yet.

## What it does

- **Role classification** (`src/model/precision/policy.h/.cc`): maps expanded descriptor role names to semantic
  kinds:
  `embedding, output_head, norm, router, state, hyper_connection, shared_expert, routed_expert, attention,
  linear_attention, mlp, ple_ngram, vision, audio, drafter, unknown`.
  Classification is by role name tokens (documented in code): norms/state params, router, hyper-connections,
  experts/shared experts, attention/linear attention, MLP, PLE/n-gram, towers, drafters, embedding/head.
  A descriptor can use role names that hit these patterns; explicit role tags in descriptors can replace this
  heuristic later.
- **Role floors and protection** (weight/compute floors; `protected` marks sensitive roles):

| kind | weight floor | compute floor | default compute | protected |
|---|---|---|---|---|
| embedding | bf16 | bf16 | bf16 | yes |
| output_head | int8 | fp32 | fp32 | yes |
| norm | fp32 | fp32 | fp32 | yes |
| router | bf16 | fp32 | fp32 | yes |
| state (`conv1d`, `a_log`, `dt_bias`, state) | fp32 | fp32 | fp32 | yes |
| hyper_connection | int8 | bf16 | bf16 | yes |
| ple_ngram | int8 | bf16 | bf16 | yes |
| shared_expert | int4 | int8 | bf16 | no |
| routed_expert | int3 | int8 | bf16 | no |
| attention / linear_attention / mlp / vision / audio / drafter / unknown | int4 | int8 | bf16 | no |

- **Policy schema** `b70.precision-policy.v1`:

```jsonc
{
  "schema": "b70.precision-policy.v1",
  "mode": "hybrid",              // preserve | auto | hybrid | strict | w4a16 | w8a8
  "kv_cache": "bf16",             // source | bf16 | int8 | fp8
  "state": "fp32",                // only fp32 is accepted
  "overrides": [
    { "role": "layer.*.self_attn.q_proj", "weight": "bf16", "compute": "bf16",
      "reason": "keep attention high precision" },
    { "kind": "mlp", "weight": "int8" }
  ]
}
```

  Fields are optional except `schema`; defaults are `mode=auto`, `kv_cache=bf16`, `state=fp32`. Unknown keys are
  errors. Override selectors: `role` is a glob with `*` and `?` matched against the expanded role; `kind` is a
  semantic kind; both may be given (both must match). An override needs `role` and/or `kind` and at least one of
  `weight`/`compute`. `weight` accepts `source`, `fp32`, `bf16`, `fp16`, `fp8`, `int8`, `int4`, `int3`;
  `compute` accepts the same except `source`. `reason` is optional.

### Modes (default choices before overrides)

| mode | weight defaults | compute defaults |
|---|---|---|
| `preserve`, `auto`, `hybrid` | `source` for all, except `norm` and `state` widen to fp32 | role default compute (`fp32` for norm/router/state/head/embedding, `bf16` for work) |
| `strict` | fp32 for norm/router/state/output_head; bf16 for all others | same as weight (fp32 for those four, bf16 otherwise) |
| `w4a16` | norm/state fp32; protected roles `source`; plain-float work roles (`bf16/fp16/fp32` source) → int4; already-quantized source preserved | fp32 for norm/router/state/head; bf16 for work |
| `w8a8` | norm/state fp32; protected roles `source`; plain-float work roles → int8; already-quantized source preserved | non-protected work → int8; protected roles role-default (fp32/bf16) |

`preserve`/`auto`/`hybrid` never quantize a plain source. `w4a16`/`w8a8` are explicit opt-in modes that quantize
plain-float work weights at load and mark those roles `quantized_from_plain` + `lossy_transform` + warning.
`strict` transforms quantized sources to float and marks them `source_changed` + warning.

### Resolution, floors, and visibility

`resolve_precision(policy, mapping)` resolves each role in mapping order:

1. Classify role → kind → source precision from the binding (plain BF16/F16/F32, GPTQ/fractional assumed int4
   until the quantization contract supplies its bits, unsupported → unknown).
2. Apply mode defaults.
3. Apply every matching override in file order (later matching overrides win; selection source becomes `override`
   and the reason is recorded).
4. Resolve `weight=source` to the source precision (`resolved_weight`); mark:
   - `source_changed` when `resolved_weight != source_precision`;
   - `quantized_from_plain` when a plain-float source resolves to a quantized precision;
   - `lossy_transform` when `quantized_from_plain` or when a quantized source is changed to another precision.
5. Floors:
   - a non-`source` weight or compute choice below the role floor is an **error** (protected roles cannot be
     downgraded below their floor; all roles obey their floors);
   - preserving a source that is already below the floor is allowed but marked `source_below_floor` and warned
     (the checkpoint was exported that way; no silent rewrite);
   - `state != fp32` and malformed policy fields are parse errors.
6. Unmatched overrides produce a warning, not a silent no-op.

The resulting report prints per role: `source`, resolved `weight`, choice (`source` or precision), selection
origin (`default/mode/override`), resolved `compute`, selection origin, protected/changed/quantized/lossy/
below-floor flags and override reason. JSON output includes the same fields plus policy/error/warning arrays and
`ok`.

## CLI

```
b70-inspect --descriptor FILE SNAPSHOT --precision-policy POLICY.jsonc [--json]
```

Prints the descriptor report followed by the precision section, or merges `"precision": {...}` into the JSON
object. Exit status is non-zero if either descriptor inspection or precision resolution failed. `b70-inspect
--gguf FILE` remains a separate mode.

## Implementation files

- `src/model/precision/policy.h/.cc` — enums, role profiles/classification, parser, resolver, text/JSON render.
- `src/model/CMakeLists.txt` — `b70_model_precision` static library (links `b70_model_descriptor`).
- `src/cli/inspect_main.cc` — `--precision-policy` integration.
- `tests/model/precision/precision_policy_test.cc` — parser positive/negative cases, role classification, all
  modes, overrides, floor errors/warnings, source-below-floor, text/JSON output.
- Docs `docs/24-precision-policy.md` (this file).

## Tests run

`./build-host/tests/precision_policy_test` → `precision_policy_test: OK`.
Manual `b70-inspect` with a tiny snapshot + policy: hybrid/int8/kv, embedding bf16 override, text and valid
combined JSON with precision block.

## Not yet implemented (next steps for item 5)

- Wire resolution into descriptor/runtime planning and `model::ModelFamily` / memory plan; add per-role tags to
  live buffers and startup/status output.
- Use actual quantization-contract bits for GPTQ/fractional source precision instead of assuming int4.
- Compute/accumulation precision enforcement in kernels (rounding contracts, fp32 accumulators, strict mode).
- KV cache/state policy execution and prefix-cache keys; state must remain fp32; KV options validated against
  kernels.
- Memory planner integration: per-role footprint, fallback order and fail-early on protected floors.
- Calibration/measurement of model-specific defaults (quality/speed gates) before changing auto defaults.
- Explicit role tags in descriptors to avoid relying on name-token classification; override matching against
  canonical tags.
