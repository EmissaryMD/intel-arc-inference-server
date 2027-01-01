#pragma once
// The small test family's settings (model/settings.h), the same on 1, 2 and 4 cards but for the prompts a call takes.
#include "model/settings.h"

namespace small {
constexpr char kSettingsText[] = R"({
  "name": "small",
  "chat_format": "none",
  "splits": { "1": {}, "2": { "pairs_from": 2 }, "4": {} },
  "requests_a_card": 8,
  "experts": null,
  "ngram": null,
  "far_steps": null,
  "read_groups": null,
  "row_limits": null,
  "short_head": null,
  "linear_inputs": null,
  "memory": {
    "compression": { "1": { "on": false, "source": { "basis": "estimate" } },
               "2": { "on": false, "source": { "basis": "estimate" } },
               "4": { "on": false, "source": { "basis": "estimate" } } }
  },
  "prompt": {
    "direct_rows": null, "selection": null, "short_calls": null, "recurrent_call_rows": null, "choice_rows": null, "choice_tops": null, "choice_slices": null, "laid_rows": null,
    "delta_blocks": null,
    "key_spans": null, "read_launches": null,
    "int8_products": null, "int8_bf16_rows": null,
    "whole_columns": null,
    "state_images": null,
    "activation_in_product": { "1": { "l0": false, "l0_int8": false, "source": { "basis": "estimate" } },
                               "2": { "l0": false, "l0_int8": false, "source": { "basis": "estimate" } },
                               "4": { "l0": false, "l0_int8": false, "source": { "basis": "estimate" } } },
    "sum_in_product": null,
    "row_split": { "1": { "l0": { "min_rows": 8, "source": { "basis": "estimate" } }, "l0_int8": null },
               "2": { "l0": { "min_rows": 8, "source": { "basis": "estimate" } }, "l0_int8": null },
               "4": { "l0": { "min_rows": 8, "source": { "basis": "estimate" } }, "l0_int8": null } },
    "exchange": { "1": { "lanes": 2, "waits": "word", "sums_l0": "bf16", "sums_l0_int8": "bf16", "source": { "basis": "estimate" } },
               "2": { "lanes": 2, "waits": "word", "sums_l0": "bf16", "sums_l0_int8": "bf16", "source": { "basis": "estimate" } },
               "4": { "lanes": 2, "waits": "word", "sums_l0": "bf16", "sums_l0_int8": "bf16", "source": { "basis": "estimate" } } },
    "cut": { "1": { "width": [{ "rows": 32 }], "rows": [{ "from": 0, "rows": 32, "even": 8 }], "joined": false, "by_position": false, "runs": 3, "block": 16, "grid": 8, "stride": 16,
                      "l0": { "multiple": 8, "margin": 1 }, "l0_int8": { "multiple": 8, "margin": 1 }, "source": { "basis": "estimate" } },
               "2": { "width": [{ "rows": 32 }], "rows": [{ "from": 0, "rows": 32, "even": 8 }], "joined": false, "by_position": false, "runs": 8, "block": 16, "grid": 8, "stride": 16,
                      "l0": { "multiple": 8, "margin": 1 }, "l0_int8": { "multiple": 8, "margin": 1 }, "source": { "basis": "estimate" } },
               "4": { "width": [{ "rows": 32 }], "rows": [{ "from": 0, "rows": 32, "even": 8 }], "joined": false, "by_position": false, "runs": 3, "block": 16, "grid": 8, "stride": 16,
                      "l0": { "multiple": 8, "margin": 1 }, "l0_int8": { "multiple": 8, "margin": 1 }, "source": { "basis": "estimate" } } }
  },
  "choices": {
    "draft_behind_verify": { "1": { "requests": { "least": 2, "most": 8 }, "source": { "basis": "estimate" } },
               "2": { "requests": { "least": 2, "most": 8 }, "source": { "basis": "estimate" } },
               "4": { "requests": { "least": 2, "most": 8 }, "source": { "basis": "estimate" } } },
    "plain_share": { "1": { "share": 0.65, "source": { "basis": "estimate" } },
               "2": { "share": 0.65, "source": { "basis": "estimate" } },
               "4": { "share": 0.65, "source": { "basis": "estimate" } } },
    "prompt_share": { "1": { "share": 0.8, "source": { "basis": "estimate" } },
               "2": { "share": 0.8, "source": { "basis": "estimate" } },
               "4": { "share": 0.8, "source": { "basis": "estimate" } } },
    "shared_prompt": { "1": { "rows": 64, "first_keeps": true, "source": { "basis": "estimate" } },
               "2": { "rows": 64, "first_keeps": true, "source": { "basis": "estimate" } },
               "4": { "rows": 64, "first_keeps": true, "source": { "basis": "estimate" } } },
    "draft_trees": true
  },
  "prices": {
               "1": { "depths": [0],
                      "steps": [{ "rows": 1, "ms": [6.4] }, { "rows": 4, "ms": [7.6] }, { "rows": 8, "ms": [9.2] },
                                { "rows": 16, "ms": [12.4] }],
                      "passes": [{ "kind": "dflash2", "rows": 8, "ms": [1.4] }, { "kind": "dflash2", "rows": 32, "ms": [2.6] }],
                      "calls_l0": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }],
                      "calls_l0_int8": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }], "source": { "basis": "estimate" } },
               "2": { "depths": [0],
                      "steps": [{ "rows": 1, "ms": [6.4] }, { "rows": 4, "ms": [7.6] }, { "rows": 8, "ms": [9.2] },
                                { "rows": 16, "ms": [12.4] }],
                      "passes": [{ "kind": "dflash2", "rows": 8, "ms": [1.4] }, { "kind": "dflash2", "rows": 32, "ms": [2.6] }],
                      "calls_l0": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }],
                      "calls_l0_int8": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }], "source": { "basis": "estimate" } },
               "4": { "depths": [0],
                      "steps": [{ "rows": 1, "ms": [6.4] }, { "rows": 4, "ms": [7.6] }, { "rows": 8, "ms": [9.2] },
                                { "rows": 16, "ms": [12.4] }],
                      "passes": [{ "kind": "dflash2", "rows": 8, "ms": [1.4] }, { "kind": "dflash2", "rows": 32, "ms": [2.6] }],
                      "calls_l0": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }],
                      "calls_l0_int8": [{ "rows": 8, "ms": 9 }, { "rows": 64, "ms": 37 }], "source": { "basis": "estimate" } }
  },
  "sampling": { "release": null, "presence": { "thinking_off": 1.5, "thinking_on": 0, "card": true } }
}
)";
constexpr auto kSettings = common::jsonc::read<model::Settings>("small", {kSettingsText, sizeof kSettingsText - 1});
static_assert(kSettings.ok, kSettings.error);
}  // namespace small
