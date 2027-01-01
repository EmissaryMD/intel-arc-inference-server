# Adding a model

This page says how a model is added to the engine: the folder, the settings file with every entry, the questions a plug-in
answers, the table of its tensors, its chat format, the lists it is entered in, and the lints and tests that prove it.
[04-architecture.md](04-architecture.md) describes the parts that ask the questions.

A **plug-in** is the code that says what is particular to one model. The engine asks it for data and launches, and runs
every flow itself: it loads, submits, waits, batches requests, reads prompts, drafts and moves conversations. A plug-in does
none of these.

Three plug-ins are worth reading beside this page:

- `tests/model/small_family/` is a model of two layers with no checkpoint. Its kernels are host functions, run on a
  stand-in for the Level Zero driver that needs no card (`tests/l0/ze_null.h`), so it computes real values on one card,
  two and four;
- `src/model/muse15/` is Muse Glimmer 1.5, a dense model with an image tower and a chat format of its own;
- `src/model/d1/` is d1-Omni-2B, a model that reads and does not write.

**Contents**

- [The folder](#the-folder), [the settings file](#the-settings-file), [the limits](#the-limits)
- [What the model is](#what-the-model-is-modelfamily), [the model on one card](#the-model-on-one-card-familycard),
  [the prompt pass](#the-prompt-pass-promptunits), [what a drafter reads](#what-a-drafter-reads-taps)
- [The table of tensors](#the-table-of-tensors), [routed experts](#routed-experts),
  [shared blocks](#shared-blocks), [the chat format](#the-chat-format), [towers](#towers),
  [a model that does not write](#a-model-that-does-not-write)
- [Where a model is entered](#where-a-model-is-entered), [lints](#lints),
  [tests a model gets by its name](#tests-a-model-gets-by-its-name), [the checks, in order](#the-checks-in-order)

## The folder

A model is one folder, `src/model/<model>/`. It holds the settings file and what only this model has. Muse Glimmer 1.5's:

| File | What is in it |
|---|---|
| `config.jsonc` | the settings: what the model runs on, what runs beside it, and what the engine is measured to run best with |
| `limits.h` | what the plug-in takes of the settings |
| `muse15.h`, `muse15.cc` | the description: layers, widths and constants, held to the checkpoint's `config.json` |
| `tensors.h` | the table of its weights |
| `family.h`, `family.cc` | the `model::ModelFamily`: what the model is, its plan, its shares |
| `share.h`, `sizes.h` | what one card holds, and the bytes of it |
| `lists.h`, `lists.cc` | the numbers of rows its decode kernels are built for, in groups; the table of lists for a number of requests is made of them (`src/mqb/andermatt/lists.h`) |
| `card.h`, `card.cc`, `record.cc` | the `model::FamilyCard`: the answers to the card engine, the launches of a list |
| `prompt.h`, `prompt.cc`, `crossings.h` | the `mqb::prefill::PromptUnits`: the layers of a prompt chunk, and what crosses between the cards |
| `chat.h`, `chat.cc`, `chat_muse.*`, `chat_output.*` | the chat format: the prompt's renderer, the parser of an answer |
| `media.*`, `picture.*`, `tower.*` | the image tower: the processor's sizes and patches, the launches |
| `CMakeLists.txt` | the libraries of the folder |

How the files are cut is the model's choice; the interfaces are not. They are plain abstract classes:
`src/model/model_family.h`, `src/mqb/prefill/units.h`, the first part of `src/mqb/speculation/speculation_engine.h`,
`src/mqb/chat/format.h` and `src/mqb/media_tower/units.h`. Their comments say for every call when it is made and what the
answer may not do. No call is made per launch or per row: a plug-in's per-row work is in the lists it records.

What two models need lies once, in `src/mqb/`. A tower several models share is a folder of its own beside them, such as
`src/model/qwen_vision/`

Two words appear throughout. A request's **place** is its number on the copy, from 0. A **seat** is a card's number among
the cards that share a copy, with what reaches the other cards from there.

## The settings file

`src/model/<model>/config.jsonc` is JSON with `//` comments to the end of a line and no comma after a last entry. The build
reads it into `model::Settings` (`src/model/settings.h`) while the program is compiled: a file that lacks a needed field,
names a field the struct does not have, or holds a value of the wrong kind or outside its range stops the build, and the
message names the file, the line, the field and the reason.

It does not repeat what the checkpoint's own `config.json` says, what a flag sets or what the start computes.

The beginning of Muse Glimmer 1.5's:

```jsonc
{
  "name": "Muse Glimmer 1.5",
  "chat_format": "muse_glimmer",

  "splits": { "1": {}, "2": { "pairs_from": 2 } },

  "media": {
    "image": { "patch": 14, "temporal": 2, "merge": 2, "layers": 50, "width": 1536, "heads": 16, "mlp": 8960,
               "positions": 32, "projector": 4096, "norm": 0.00001, "theta": 10000, "stream": "fp32",
               "transparency": "key" }
  },

  "drafters": [
    { "kind": "dflash2", "hidden": 6656, "heads": [32, 8, 128], "inter": 19968, "taps": [1, 13, 25, 37, 49], "block": 16,
      "linear_inputs": null, "window": 2048, "vocab": 202048, "mask": 201818, "eps": 0.00001,
      "repos": ["meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"] }
  ],

  "linear_inputs": "int8",

  "memory": {
    // Without it the plain step is 0.4 % slower on one card at 4k, 0.3 % at 32k
    "compression": {
      "1": { "on": true,
             "source": { "basis": "measured", "driver": "26.44.40734.11", "card": "B70", "date": "2026-12-27" } }
    }
  }
}
```

Two forms come back in many entries:

- **By split.** A value that depends on the number of cards stands under the number of cards that share one copy of the
  model: `"1"`, `"2"`, `"4"` or `"8"`. A value for a split is never taken from another one: a start on a split without a
  value it needs is refused.
- **`source`.** What a value rests on: `measured` with `driver`, `card` and `date`, or `estimate` where no pair was timed. A
  `measured` value without the three does not build.

### Every entry

| Entry | What it says | Needed | What the build checks |
|---|---|---|---|
| `name` | the model as the start's lines and messages name it | yes | |
| `chat_format` | the name of its chat format, as the registry knows it | for a model with chat routes | nothing; the start refuses a name the registry does not know |
| `splits` | on how many cards a copy runs, an entry a number | yes | at least one entry |
| `splits.2.pairs_from` | on four cards: two pairs from so many requests on; absent: they do not become pairs | no | stands under `"2"` alone, at most 64 |
| `media.image` | the sizes of the image tower | for a model that sees | ranges; whole heads; width, heads and merge are what its kernels are compiled for. `stream` is how the tower keeps the running sum of its layers: `bf16`, or `fp32` where a value of it grows so large that its rounding moves the others. `transparency` is what its processor reads of a transparent pixel: `white`, or `key` where the processor fills those of a transparency key itself |
| `media.audio` | the spectrum and the sizes of the sound encoder | for a model that hears | ranges; bands, channels, width, heads, taps and reach are what its kernels are compiled for |
| `drafters` | the drafters with a checkpoint of their own, up to four | no | the kinds the plug-in takes; the shape its kernels are compiled for |
| `experts` | how experts that do not fit the cards are served; absent: every expert lies on the cards, or the model has none | no | `ahead` and `host` are what the plug-in is built for |
| `far_steps` | `from`: the position from which on a step reads its keys in the form for long chats, alone and beside others; `null`: one form at every position | yes | the plug-in reads it |
| `short_head` | by split: a 2-bit copy of the output head finds the candidates of every id whose row no request reads; `several`: in the lists of several requests too, false: in a request's own alone; `null`: every id comes from the whole head | yes | the plug-in reads it |
| `linear_inputs` | what a step hands the linears, by the activations they were trained on: `int8`, a row's codes under one scale; `null`: bf16 rows. A drafter's entry states its own | yes | the forms the plug-in's steps have; `null` at a drafter |
| `far_steps` | by split: `rows`, `from`, the steps of one request that read their keys in the form for long contexts, and from which position on; `null`: the model has one form | yes | rising by `rows` |
| `read_groups` | by split: `steps`, a list of `rows` and `groups`: from so many rows on a step's attention starts so many work-groups for each block of keys; the same bits at any number; `null`: one | yes | rising by `rows`; the groups its kernels are built for |
| `row_limits` | by split: `rows`, `upto`, the numbers of rows at which one request's chain is verified up to a position alone; `null`: at every position | yes | rising by `rows` |
| `memory.compression` | by split: `on`, whether the weights' card memory is asked for with the driver's compression | for each split | |
| `prompt.int8` | the line a start with `--prefill-backend l0-int8` prints: `faster`, `copies` | no | |
| `prompt.int8_products` | by split: the kinds of products of the int8 prompt pass, a list of `kind`, `int8` (whether the pass multiplies it in int8), `ulp` and `ms` (its distance from fp32 and its time, in int8 and in bf16, once measured); `null`: no such pass | yes | the kinds the plug-in has in int8, every one of them named, `scores` over int8 K/V rows alone (`prompt.int8.cache`); `int8: false` where it has the kind in bf16 in that pass too |
| `prompt.whole_columns` | by split: for chunks of up to `rows` rows a product whose weights lie unturned has all its columns unpacked at once, not in runs; the same bits. `null`: no such product | yes, `null` where none | |
| `prompt.state_images` | the images of requests' states that wait at a call's snapshot points until their saves have read them: `images` a walk, beside one for each request where `a_request`; joined chunks have one each at least. `null`: the rows behind a point leave its state as it is, or there is none | yes, `null` where none | 1 to 16 |
| `prompt.activation_in_product` | by split: `l0`, `l0_int8`, whether the feed-forward's first product of that prompt pass ends in the activation (`true`) or a launch behind it makes it (`false`) | for each split | the ends the plug-in's lists have |
| `prompt.sum_in_product` | by split: `l0`, `l0_int8`, whether the product whose rows are added to another's ends in that sum; `null`: the plug-in has no such product | yes | the ends the plug-in's lists have |
| `prompt.choice_rows` | by split: the rows of a chunk whose sparse attention chooses its positions at once, at most; the same bits at any number; `null`: no attention that chooses each row's positions | yes | the plug-in reads it |
| `prompt.choice_tops` | by split: from how many `positions` and `rows` on a chunk's sparse attention finds each row's positions by the largest score of each eight; the same positions at any number; `null`: every score is read, or no such attention | yes | the plug-in reads it |
| `prompt.choice_slices` | by split: up to how many `rows` of a chunk a sparse attention chooses each row's groups in two launches, the best of each slice of the scores first; the same groups at any number; `null`: one launch chooses, or no such attention | yes | the plug-in reads it; the rows its scratch has room for |
| `prompt.laid_rows` | by split: from how many `rows` of a chunk on those of the routed experts are laid in the order of their sort; the same bits at any number; `null`: the experts' form has one way, or no routed experts | yes | the plug-in reads it |
| `prompt.key_spans` | by split: chunks of up to `rows` rows from position `from` on (`with_own`: held against the end of the chunk) read the keys in spans side by side; `int8_rows`: up to so many rows read int8 keys and values as they lie; `null`: every chunk reads them in one walk | yes | the plug-in reads it; the rows its scratch has room for |
| `prompt.read_launches` | by split: `launches`, the rows of one launch of a chunk's walk over the keys, from a position (`from`) on, for the walks the entry's `pages`, `int8_scores`, `int8_only`, `wave` and `chunk` name; the same bits at any number; `null`: one launch | yes | the plug-in reads it |
| `prompt.delta_blocks` | how many rows of a prompt go through a delta net's state in one block; `null`: one by one, or no such net | yes, `null` where none | the block its kernels are built for; `by_position` in every cut, with `multiple`, `grid` and `block` multiples of it |
| `prompt.row_split` | by split: from how many rows of a chunk on each card computes its own run of the rows | yes, `{}` where none | the plug-in has lists that split; its grid |
| `prompt.exchange` | by split: the chunks in flight, how a list waits for a crossing, the form of the partial sums | for each split of several cards | the plug-in's chunks in flight, distance, waits and forms |
| `prompt.cut` | by split: how a prompt is cut into chunks and where its state is kept | for each split | the widest chunk, the runs a call, whether walks are joined |
| `choices.draft_behind_verify` | by split: the numbers of requests (`least`, `most`) at which the next round's draft is submitted behind a step's verify; `null`: at none | yes, `{}` where none | the most requests a copy holds |
| `choices.plain_share` | by split: `share`, the part of its speed without drafts below which no request falls; 1: no request pays for the drafts of the others, lower: more text in total, 0: nothing is held | for each split | 0 to 1 |
| `choices.prompt_share` | by split: `share`, the part of the best speed a prompt is read at below which no prompt call beside answers falls; higher: long prompts end earlier and the answers beside them write slower meanwhile; a call takes 400 ms at most | for each split | 0 to 1 |
| `choices.shared_prompt` | by split: `rows`, the fewest ids a request saves by waiting until another one has read the start both prompts have; null: none waits, each reads its whole prompt; `first_keeps`: whether the first chat with a system prompt and tools has its state kept at their end (one more snapshot point for that chat), or the second | for each split | 1 or more, or null |
| `choices.draft_trees` | whether a request's drafts may branch | yes | the plug-in has lists that verify trees |
| `prices` | by split: what a step, a draft pass and a prompt call take, in ms: the times the rounds are planned with until the server has timed its own | for each split | requests and kinds the plug-in takes; a time for each depth |
| `sampling.release` | for a release without a `generation_config.json`: the id that ends an answer (`end_id`) and what a request that names nothing is sampled with; `null`: the checkpoint's file says it | yes | |
| `sampling.presence` | the presence penalty of a sampled request that names none, with thinking off and on; `card`: whether the values are the model card's; `null`: no penalty | yes | |

The structs beside the reader say every field in a comment. The nested ones:

**`drafters[]`** (`BlockDrafter`). The first group describes the drafter as its own `config.json` must; a drafter that says
otherwise is refused at the start.

| Field | What it says | Needed |
|---|---|---|
| `kind` | `dflash2` or `dspine` | yes |
| `hidden`, `inter` | the width of its rows, which is the model's, and of its MLP | yes |
| `heads` | three numbers: of the queries, of the keys and values, the values a head | yes |
| `layers` | its layers | no, 5 |
| `taps` | the model's layers whose outputs it reads, rising | yes |
| `block` | the rows it drafts at once, the newest token's among them | yes |
| `window`, `window_at_most` | the positions a row attends to; whether a smaller window is run too | `window` |
| `whole_layers` | its last layers that read the whole context, without rotary positions, where the others have a window; their rows lie on the pages of the model's K/V pool, which holds them when its `Taps` answer `position_rows()` | no, 0 |
| `readout` | whether it reads what the block behind a tapped layer reads, behind its norm, not the layer's output | no |
| `conv`, `picks` | the rows its convolutions reach over, the candidates it ranks for a row | no, 2 and 16 |
| `linear_inputs` | the quantised activations it was trained on: `null`, no drafter's linears read any | yes |
| `causal` | whether a row of the block attends to those before it alone | no |
| `vocab` | the rows of the embedding it shares with the model | yes |
| `mask` or `live` | the id of the rows to fill in, or the number of ids it is one of | exactly one of them |
| `of_layers`, `rank`, `code`, `softcap`, `eps` | the layers it was trained over, its selector's rank, a code bridge's width, the cap of a pick's score, its norms' epsilon | no |
| `repos` | the checkpoints a user can download, the preferred first: `--spec auto` takes the first one that is there | no |
| `automatic` | whether `--spec auto` takes it; `false`: `--spec dflash` alone does | no, true |
| `outdated` | releases with a newer replacement: `source`, `newer`, `repo`. The start names what replaces a drafter made from one | no |

A drafter that is part of the model's own checkpoint has no entry: the plug-in hands it out ([Taps](#what-a-drafter-reads-taps)).

**`experts`** (`src/mqb/experts/settings.h`)

| Field | What it says |
|---|---|
| `lend` | the card memory that holds experts while nobody else uses it: `prompt` (the prompt pass's scratch), `requests` (the buffers of requests nobody uses), `pool` (the KV pool's pages not yet in use) |
| `ahead` | the places a prompt's next layers are read into, at least; a start takes more where its chunks stand further apart and they cost few experts |
| `copy_from_rows`, `copy_from_chunks` | from so many prompt rows, and so many chunks in flight together, on the missing experts are copied to the card ahead of their layers; below, the card reads them in host memory |
| `pieces_from_rows`, `copy_piece_mb` | from so many rows of a chunk on the copies run in pieces of that size between the crossings of the cards |
| `host` | who computes the experts in host memory where `--host-experts` does not say it: `auto`, `gpu` or `cpu` |

**`prompt.row_split`**: `l0` and `l0_int8`, a range of rows for each prompt pass (`min_rows`, `max_rows`, `max_chunks`,
`source`) or `null`; and the grid the plug-in's kernels need: `step`, `tile`, `tile_rows`, `back`, `last`

**`prompt.exchange`**: `lanes` (chunks in flight), `waits`
(`event` or `word`), `sums_l0` and `sums_l0_int8` (`bf16` or `int8`), `source`

**`prompt.cut`** (`Cut` in the header, `src/mqb/prefill/cut.h` for what each value does)

| Field | What it says | Needed |
|---|---|---|
| `width` | the rows a start plans the prompt scratch for first, by the requests at once where they differ: `[{ "rows": 4096 }, { "rows": 2048, "requests": { "least": 2, "most": 16 } }]`. The last entry that has the number is taken | yes |
| `wider` | the scratches past `width` that a start takes instead where the cards have the room, and what each may cost | no |
| `rows` | how a walk is cut, by the rows the prompt has to read: `[{ "from": 0, "rows": 2048 }, ...]`. `rows`: how much of the scratch a chunk uses (none: all of it). `even`: a walk of at least `even_least` rows is shared out evenly over `even_over` chunks (none: those in flight), on a multiple of `even` (none: the chunks are filled in order). `together`: the chunks of a walk may share the calls whose launches take their rows side by side, a layer's experts | no: chunks as wide as the scratch, filled in order |
| `wide_l0_int8` | `rows` and `wider` of the int8 pass where it reads faster the wider its chunks are | no |
| `joined` | whether a walk may hold more chunks than are in flight, each beginning beside the end of the one before | yes |
| `by_position` | whether `multiple` counts from the prompt's position 0, or from a run's first row in the chunk | yes |
| `runs` | the most prompts a call reads side by side | yes |
| `block`, `grid`, `stride` | the rows between two points where the state is kept, the rows such a point is a multiple of, how far they are apart inside a long prompt | `block`, `grid` |
| `slack` | the rows a prompt's last chunk may be wider | no |
| `l0`, `l0_int8` | for each pass: `multiple` (a cut is one of it), `whole`, `least`, `tail`, `margin`, `image_back` (the rows of a call that may follow a kept state; none: any) | both, with `multiple` |

**`prices`**: `depths`, up to four context depths; `steps`, `passes` and the prompt calls `calls_l0` and `calls_l0_int8`, each
by its rows. A step and a pass hold one time, or one for each depth; `requests` where a list takes several, `kv8` where the
int8 KV cache differs, `basis` where an entry rests on something else than the block. `rest` and `trees` are the host's time
between two rounds and what a list of trees takes over one of chains.

A new model starts with every `source` at `estimate` and the values of the model nearest to it.

## The limits

`limits.h` states what is true of the plug-in, whatever the number of cards (`model::Plug`, `src/model/limits.h`): the widest
prompt chunk its scratch can be planned for, the chunks in flight its buffers can be sized for, the forms its sums cross in,
whether it splits rows, how far a row reads behind itself, whether a chunk's ids are its own and whether it verifies trees;
beside them its drafters, the sizes its towers' kernels are compiled for and what serves its experts in host memory. Each is
the constant its buffers are made with. `limits_of` works out from it what the plug-in takes on each number of cards
(`model::Limits`): the requests, the runs of a call, the lanes, the waits, the split of rows. `tests/model/limits_test.cc`
has the numbers of every model written out.

`family.cc` holds the two together:

```cpp
static constexpr Check kFits = fits(kMuse15, "src/model/muse15/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);
```

A file that asks for more does not build:
`src/model/inkling2/config.jsonc: prompt.cut.2.rows[1].rows asks for 16384, the plug-in takes 4096 (2 cards)`. Every field of
the settings names who holds its value (`src/model/holders.h`); a new field that names nobody does not build either.

## What the model is: `ModelFamily`

One object per model, constant.

| Question | Answer |
|---|---|
| `info()` | the `FamilyInfo` below |
| `takes(checkpoint)` | whether a checkpoint is this model's, from its `config.json` and folder name (`CheckpointFacts`) |
| `crosses(ask, cards)` | the landings and events the decode lists need between the cards, on two and more: on one card nobody asks |
| `plan(checkpoint, ask, rank, cards)` | the card memory the share of card `rank` needs, before anything is loaded: weights, KV cache, state, scratch, and weights left in host memory |
| `beside(...)` | the taps a share will have, with no memory behind them, so that a drafter's memory is planned too. Default: no drafter with memory of its own |
| `at_width(checkpoint, ask, spare)` | what a start holds with a prompt scratch of a given width, for a model whose weights may also lie in host memory. Default: the same at every width. The free host memory it plans with is `mqb::experts::host_free(ask.host_free)`, and `ask.host_tables` says that another copy already holds the model's tables there (`src/mqb/engine/host_plan.h`) |
| `pool_growth(ask, cards)` | for a model that keeps something in the memory the KV page pool's last pages would take: the pages at the start and the pages per loan. Default: all pages from the start |
| `cards(ctx, checkpoint, ask, seats)` | the shares, one a card: the tables loaded, buffers made, nothing recorded |
| `media(ask)` | its tower for a kind of file. Default: none |
| `routes(checkpoint, media)` | routes of its own. Default: none |

A **landing** is a small buffer in one card's memory that another card's kernel writes and this card's kernel polls. An
**event** is a point where one card's list waits on the device for another card's.

`FamilyInfo` is what programs and components read instead of asking which model they have: the name, the settings and the
limits; the vocabulary and the trained context; the requests a card holds at once; the drafters by kind; the prompt passes
(`l0`, `l0-int8`); the KV cache forms a user can choose and the one the int8 pass runs on; whether it takes files, writes and
answers the chat routes; the names of its own options; and a text that tells its `tokenizer.json` from another model's.

`CopyAsk` is what a copy is asked to hold, the same for every card: the longest request, the requests at once, the pool's
pages, the KV form, the prompt pass and its chunk's rows (as the user asks, else as the settings say), the drafter with the layers it taps, the most drafts a step
verifies and the most rows of a step it takes in this build (no list of the model has more), `deterministic`, image input, the folder of `--weights-cache`, and the model's own options. `check_ask`
(`src/model/ask_check.h`) refuses what no copy of the model is; the plug-in refuses the rest by name.

`plan()` and the share must agree: the memory a share reports is what it allocates.

What a model states of its memory, and what the platform makes of it:

- **Rooms** (`src/mqb/serve/rooms.h`): the bytes of each buffer, named once in a struct, and whether it stands once, for every
  request or for every chunk of a prompt under way. `Rooms` adds them up, with the pool's pages, the tables of pages and the rows a
  drafter reads
- **Pool rows** (`src/mqb/mnemosyne/pool_rows.h`): what a position leaves in the layers (`PoolLayers`: a row's bytes for keys, values,
  their scales, and what of a row this card holds) and which allocations hold it. From that one statement come the allocations'
  bytes, a layer's pointers for the prompt and the step, the tensors of a stored conversation, a page's parts where the pool
  grows, and the rows a kept branch of drafts moves
- **Second forms** (`src/mqb/serve/second_forms.h`): weights that a card also holds in another form where there is room, such as
  the prompt pass's unpacked copies, in the order they are worth it. Which of them lie on a card follows from the bytes left over
- **Left over** (`src/mqb/serve/left_over.h`): for a model with routed experts, how the memory beside the least plan is shared
  between the pool's loans, the experts and the second forms

## The model on one card: `FamilyCard`

The card engine calls a `FamilyCard` from one thread at a time. A call of it never submits, never waits, keeps no pointer
into an argument, and takes no card memory after `cards()` returned, except a list's own scratch and the spare bytes its
seat names.

### The lists

A **list** is a recorded sequence of kernel launches. The model declares which ones it can record; the rounds choose
among them.

| Question | Answer |
|---|---|
| `lists()` | the table, one `ListRow` per list, the same on every card of the copy |
| `words(key)` | the blocks of memory the list reads and writes, each with its place on the card and the host's copy |
| `record(key, reach, into)` | the list's launches into the list handed in; returns the position up to which the recording holds |
| `page_table()` | where the kernels read a request's page numbers, if the model has such a table |

A `ListRow` says:

- the **role**: `Step` (the pending token and drafts behind it), `Tree` (drafts that branch), `Best` (each row's best
  candidates, behind a step), `Settle` (kept rows into the state, before it is read), `Keep` (what keeping rows needs);
- `rows`, the rows it computes, and `least` / `most`, the requests it takes; both 0 for a list of one request's own;
- `deal`, how the rows are shared out, such as 8, 4, 4;
- `from` / `upto`, the positions it is taken at, where the kernels change with depth;
- `exact`, whether a row's bits are those of the one-row step. A list that is not is left out under `--deterministic`;
- `bound`, whether its launches are bound to the buffers of particular requests, and how many such recordings are kept;
- `whole`, `paged`, `logits`, `both`, `variants`, `grouped`, `at_start`, `run`, `kept`, described in the header.

The number of requests at once is data of these rows. A plug-in states every list with the requests it is for and leaves out
those a copy cannot fill (`ListRow::held_by`); a buffer's size comes from the widest row of the table (`most_rows`). Where a
request's KV rows lie in the pool, in order or on any pages, is `model::pages_of`, the same answer for every model.

The host copies in the words at the head of a list and out at its end; the card engine records both around the model's
launches. A step's list is recorded in one order for every model (`walk_step`, `src/mqb/engine/step_walk.h`): the embeddings, the
layers, the last norm with the head and the best ids, and what a drafting layer keeps of the rows. A model gives the launches of
each part.

### A step

| Question | Answer |
|---|---|
| `set_step(key, runs)` | writes the ids, positions and row tables of the step into the host's copy of the words; returns the variant of the list to run. The card engine has held the runs to the list, the vocabulary, the context and their pages |
| `host_side(key)` | for a model whose experts the CPU may compute: its side for this list. The card engine readies it, asks whether the step hands off and takes the list's form for it. Default: none |
| `step_rows(key, run)` | where the list's answers lie once it has ended: best ids per row, their values where a card holds a share of the head, the logits |
| `comes(next)` | ids of requests' next steps are known: for a model that reads rows of a table by them ahead of the step. Told to the first card as an answer is kept and as drafts are made. Default: nothing |
| `fed(key, runs)` | for a part that feeds a running list, such as rows read from a drive. Default: nothing |
| `stepped(key, ended)` | puts back what `set_step` changed for requests that had no rows. Default: nothing |
| `shape_logits(row)` | for a model that shapes its logits behind the head, on the host. Default: nothing |

A **run** is one request's rows of a step: its position, its pending token id, the drafts behind it, their parents where
they form a tree, its first row in the list and its pages.

### Keeping rows

A step computes more rows than a request keeps. `keep(kept, run)` is told what each request keeps and names the `Keep`
lists that must run before those requests' next lists. A model may need none, or may leave kept rows to the request's
next list or to its `Settle` list; `settled(request)` then says whether the state on the card is the request's state.

A step of draft trees may keep a branch, whose rows do not lie one behind the other. Where the next round's draft waits on
the cards behind such a step, `path_lists(step, runs, run)` names the `Keep` lists that put any branch kept of it in order,
before the host knows which: they wait in front of that draft and read their words when they start. `no_path(step, runs)`
sets those words to move nothing until `keep` has written them. Without the two (the default) the draft is made again
behind a branch.

### A conversation

| Question | Answer |
|---|---|
| `state_pieces(request, pos, load, snapshot, out)` | the state of a request as pieces of card memory |
| `kv_tensors()` | the tensors on the pool's pages: where each lies, its bytes a position, what of a row this card holds, and whether a row needs the next id (`behind`: a drafting layer's, which the next call writes). The card engine copies a conversation's rows and a page from them |
| `saved(...)`, `restored(...)` | what the host does to the stored image, or beside the card's state, once the copies have ended |
| `state_bytes()` | the size of a state's image |
| `kv_key()` | what a stored conversation's rows must agree on with the copy that takes it up |
| `placed(request, pos, pending)` | writes the model's words for where a request now stands |
| `media(request, rows)` | takes a request's image rows. Default: none |

A **piece** is a run of bytes, rows with a stride, or zeros. A plug-in only describes where things lie; the copier in
`src/mqb/mnemosyne` makes every copy. The image of a state has one layout whatever the number of cards, so a conversation
saved on one card loads on two.

### Lending memory

A model that keeps something it can do without in card memory, such as experts or a second form of its weights,
can lend it to the KV page pool: `lends()` says how many pages and from what, `lend_pages()` and `take_back()` move them.
`wants_idle()` and `idle()` give a model the moment when no list runs, for host work that must not meet one.

`memory()` reports the card memory the share holds, for the startup's memory lines.

## The prompt pass: `PromptUnits`

XMXCaesar cuts a prompt into chunks and walks them; the model says what a chunk computes. A **unit** is the part of a
chunk's commands that ends where rows cross between cards, or where the chunk ends. On one card a chunk is one unit.

| Question | Answer |
|---|---|
| `room(pass)` | what the card's prompt scratch holds |
| `begin(plan, runs)` | the host's work before a call: positions and words staged, state named |
| `units(chunk)` | what is true of each unit of a chunk on several cards (`Unit` in `src/mqb/prefill/order.h`): its work, the bytes that cross behind it, the state it reads and leaves, the scratch it writes and keeps, which layer of experts it computes, the card that computes it alone where not every card has a share, whether it waits for the rows that crossed in front of it. XMXCaesar works out the order of the chunks in flight from it. Default: one unit |
| `copies_ahead(plan, walk)` | into how many places this card copies experts ahead of the walk's chunks (`Experts::copies_ahead`), each a layer's, or 0; the chunks stand no further apart than the card with the fewest places allows |
| `unit(chunk, unit, at)` | appends the chunk's next unit to the card's prompt list; false when it was the last |
| `end(plan, rows)` | the host's work after the call: where each request stands |
| `head(request)` | the launches of the output head for a request whose prompt ended |
| `dropped()` | releases what `begin` staged when a call failed |

A chunk says where its ids and the rows of its files (pictures, sound) lie in host memory (`Chunk::ids`, `Chunk::files`):
the platform has staged them.

Inside a unit the model records whatever lies inside the chunk: the files' rows over the embedding (`files_over`), the state
at a snapshot point, the hidden rows a drafter reads. Where that copy goes to host memory, `mqb::prefill::StateImages` says
which image a point has; the model states a state's bytes and the images of a walk. The other calls have defaults and are for
models that need them: the crossings between cards (`crossings`, `buffer`), a chunk's last commands (`tails`, `tail`), the host's work between walks (`walked`), where rows and states lie that others read
(`staged`, `image`), and rows handed back to the caller (`read`).

A model whose prompt reads rows out of a table on a drive answers `host_rows` with a source
(`HostSource` in `src/mqb/prefill/host_rows.h`): which rows a position names, and a reader for them. When they are read, how
far ahead of the cards, where they lie and when a failed read ends the call is the platform's; a part of a chunk says where
its rows will be, and the unit that reads them waits for them on the device (`arrive`). Example:
`src/model/flash_next/prompt_rows.cc`

A model says nothing about other chunks: `units` states facts, and `unit` records its launches whatever stands between two
of them. Where a unit takes less time than its rows take to cross, the model can name a place to cut its long units
(`Chunk::cuts`). `tests/mqb/fiber/ubers_meer_exchange_test.cc` replays the crossings of a model in every kind of order its
facts allow, so a fact that allows too much fails there.

`tests/common/plugin_interface.txt` lists every function a plug-in answers, each with the fact it asks for.

`FamilyCard::prompt_units(lists)` hands the object out, once, when the copy is made. `prompt_grouped()` says that its
units mark launches that run side by side.

## What a drafter reads: `Taps`

`FamilyCard::taps()` hands out one `mqb::speculation::Taps` per card.

| Question | Answer |
|---|---|
| `rows()`, `here()` | which layers' hidden rows the model writes for a drafter, how they lie, whether this card writes them |
| `step_taps(list)`, `most_step_rows()` | where the tapped rows of a step list lie |
| `step_ids(list, request)` | where a step list reads the drafted ids on the card, for a draft that rides in front of it |
| `embedding()`, `head()` | the model's embedding and output head as a drafter's launches bind them |
| `landing(rows)`, `event(n)` | the crossings a drafter's lists use |
| `step_head()` | the model's own layer that drafts one token a step, if it has one (MTP) |
| `block_head()` | the model's own block drafter, if it has one (DSpark) |
| `max_len()`, `first_len()`, `requests()` | what the copy holds |

A model without drafters answers `rows()` with no slots. A new kind of drafter is an `mqb::speculation::Kind` in
`src/mqb/speculation/kinds`, not part of a plug-in.

## The table of tensors

A plug-in does not read a checkpoint. It states its weights as a table, a line a buffer, and the loader
([13-loader.md](13-loader.md)) resolves the lines against the checkpoint, gives a plan their bytes, reads, packs, cuts them
for the cards, sends them and keeps them for `--weights-cache`. A line of Muse Glimmer 1.5's (`src/model/muse15/tensors.h`):

```cpp
{.to = &Layer::gate_up, .from = "layers.{l}.mlp.gate_proj|up_proj", .ways = kFq4, .split = Split::Outputs,
 .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {s.d.inter, s.d.inter}}; }},
```

| Field of a line | What it says |
|---|---|
| `to` | the buffer: an `mqb::loader::Slot` of the model's or a layer's struct. `behind` puts the line in one allocation with the one before |
| `from` | the checkpoint's tensors, parts apart by a bar; `{l}` is the layer's number, `{e}` an expert's |
| `ways` | the encodings it accepts and what the card then holds: `Encoding` in the file, `Form` on the card, `Making` the arithmetic between them. The first one the file has is taken |
| `split`, `cut` | what of it lies on card `r` of `N`: all, a run of the outputs, a run of the inputs, or runs of its own |
| `fuse` | how the parts lie: behind one another, or in turns of 16 outputs |
| `dims` | the inputs and each part's outputs |
| `place`, `aside` | card or host memory; where the items that do not lie on the card go |
| `experts` | the line is of a layer's experts: `split` is then among the cards that have the layer, which `mqb::experts::residence` says |
| `made`, `bytes_of` | a buffer the plug-in computes, such as a rotary table |
| `when` | a condition on the model's description |

`Table::rename` turns a release's names into the table's, `skip` names tensors nobody reads, with the reason, and `close`
refuses a checkpoint with a tensor that is neither. `mqb::loader::filled` proves while the program is compiled that every
slot has its line. A plan makes the same table and asks it for bytes, so the two cannot differ.

An encoding, form or making no line has yet is added to `src/mqb/loader`, for every model.

## Routed experts

A mixture-of-experts model states its experts once for a copy (`mqb::experts::Facts`, `src/mqb/experts/facts.h`): how many a
layer has and how many a row takes, their widths, the form each layer's are stored in, the drafting layer's, and the settings
they are served by. No plug-in says where they lie among the cards. `lies` does, for each layer: cut, a part of every expert on
every card, or whole on one card. What a card loads (`residence`), how wide its part is (`widths`), what it takes
(`held_bytes`) and the room its rows need (`widest`) follow from that.

Once the weights are loaded, the plug-in says where each layer's blocks lie (`Routed::placed`, `src/mqb/experts/routed.h`), and
from there on `Routed::step` and `Routed::chunk` describe a layer for a list of rows and for a prompt chunk. The plug-in adds
the buffers its rows pass through. A card that has nothing of a layer launches none of it (`Routed::here`), and where the plug-in
sends the cards' sums of a prompt chunk itself, `Routed::sums_of` names the one card that has some.

Where the experts do not all fit the cards, the plug-in gives the component what the rest of its plan takes (`budget` and
`least` in `start.h`). The component chooses which experts lie on which card
(`tier.h`), reads the others ahead of a prompt's chunks (`ahead.h`), lends idle card memory to them (`lend.h`) and has the
CPU compute them during a step (`host.h`). Of a prompt call the plug-in tells it the plan and asks for each chunk what it
reads ahead (`Experts::copies_ahead`, `begin`, `reads`, `end`): the settings and the plan decide it (`prompt_reads.h`). A model whose experts the CPU computes brings one function for its form of an
expert, which gives the card's bits (`src/model/flash_next/cpu_expert.cc`).

The launches are `mqb::blocks::ExpertLayer` (`src/mqb/blocks/expert_layer.h`), the same for every model. It reads the ids at
the start of a row's route words and nothing else of them. The plug-in brings the router's product, an `ExpertFormat` for each
form its experts are stored in, and the launch behind the layer that takes the rows' sums. Examples: int4, int3 and int8
(`src/model/qwen4/expert_forms.cc`), 4-bit and 8-bit floats (`src/model/inkling2/expert_forms.cc`)

## Shared blocks

Before writing launches, look in `src/mqb/blocks`. A block takes the model's weights, shapes and buffers and appends the
launches to the model's list:

| Block | What it launches |
|---|---|
| `linear.h` | a linear layer, in a step of a few rows and in a prompt chunk |
| `attention.h` | gated attention: the writer of the cache, a step's read, a prompt's walk, the gate |
| `gated_delta.h` | the mixer of a gated delta-net layer, in a step and in a prompt chunk |
| `sparse_attention.h` | attention over chosen keys: the index's prep, the scores, the selection, the read, in a step and in a prompt chunk. How many positions share a key and how many a row takes is data |
| `expert_layer.h` | a layer of routed experts, in a step, a list of rows and a prompt chunk: route, the CPU's hand-off, the plan, the sort, both products, the sums |
| `expert_format.h` | what the form of an expert answers for that layer: its bytes, its binaries and grids, the order it takes a step's rows in, the tiles of a prompt chunk's sort, launches of its own, its CPU function |
| `embedding.h`, `best_ids.h`, `top_logits.h` | the rows of the embedding; each row's best token and candidates; a sampler's candidates |
| `path_mover.h`, `row_moves.h` | the kept path of a draft tree, moved into order |

The sums of partial results between cards are `src/mqb/fiber/ubers_meer_sums.h`

## The chat format

A chat format is an `mqb::chat::Format` (`src/mqb/chat/format.h`): how a chat becomes a prompt, and how reasoning, text and
tool calls are read from an answer. The settings name it, the registry knows it by that name. A syntax several models write is
a dialect in `src/mqb/chat/dialects/`: a model that writes the Qwen XML calls names `qwen` and brings nothing. Any other
format is a class in the model's folder.

| It must answer | |
|---|---|
| `prompt(ask, template)` | the prompt's text, rendered by the checkpoint's template or by code; in pieces where markers and data are encoded apart |
| `parser(prompt, tools)` | the parser of one answer |
| `guard_tags(prompt, calls)` | the markers around reasoning and calls, for the repetition guard, and what closes a reasoning |
| `call_opening(prompt, name, thinking)` | what the server writes to open a call under `tool_choice` |
| `reply_markers()`, `reply(rules, spec)` | the markers of a reply and its grammar, for structured output; `src/mqb/chat/replies.h` builds the two usual kinds |

Everything else has a default that says "nothing special": markers read by their ids (`markers`), where a system prompt ends
(`system_marks`, `system_end`), the calls' markers, banned in a chat that offers no tools and under `tool_choice` `none`
(`call_markers`), a model that has no switch for its reasoning (`closes_reasoning`), and calls that are messages to a tool
(`in_header`, `call_messages`, `header_rules`, `request_rules`).

## Towers

A model that reads images or sound hands out an `mqb::media_tower::Units` for the kind of file: the sizes of a file from its
header, the prepared input, the tower's memory and its launches. Decoding, resizing, spectra, the layers' walk and the
table of a tower's weights are shared (`src/mqb/media_tower/image`, `src/mqb/media_tower/audio`); the cache of encoded files,
the card a tower lies on and the encoder in a process of its own ([20-vision-sidecar.md](20-vision-sidecar.md)) work for every
tower.

## A model that does not write

A model whose answers are read off one prompt pass sets `FamilyInfo::writes` to false. It has no lists, pages, state or
drafter, and flags that only mean something to a writing model are refused for it. Its prompt units hand rows back
(`PromptUnits::read`), and its `model::Routes` (`src/model/routes.h`) turn a request's body into the rows to read and those
rows into the response.

## Where a model is entered

| Line | File |
|---|---|
| the model in `families()`; a chat format of its own in `chat_format()` | `src/model/registry.cc` |
| the folder; its library linked into `b70_model_registry`, a chat format's into `b70_chat_formats` | `src/model/CMakeLists.txt` |
| the settings file: its `#embed`, a `B70_MODEL_SETTINGS` line, an entry in `kAllSettings` | `src/model/settings.h` |
| the settings file in `b70_embed_hashes(model_settings ...)`, so that a change to it rebuilds what reads it | `CMakeLists.txt` |
| the model's rows and its name in the loop over the models | `tests/CMakeLists.txt` |

`b70-serve` and `b70-decode` find the model by its checkpoint; nothing else asks for it. Two models of one engine have a
folder and a settings file each: Qwen3.8-Flash-Next (`src/model/flash_next`) runs on the plug-in in `src/model/qwen4`

A model needs these only where the engine does not have them already:

| What | Where |
|---|---|
| kernels: a source, in the folder of what it computes, or its variants at the model's widths | `src/kernels/<folder>/` ([12-kernels.md](12-kernels.md#sources)), its variants in `src/kernels/<folder>/CMakeLists.txt` |
| the tuning of a decode linear at its shape | `kSmallMTuning` in `src/kernels/linear/kernels.h` |
| a block drafter's kernels at the model's width | `kTiledBuilds` or `kPackedBuilds` in `src/kernels/drafter/kernels.h` |
| an encoding of weights | `src/mqb/loader` |
| a command-line flag for an option of its own | `src/cli/serve_flags.h`, `src/cli/serve_flag_table.cc`, `src/mqb/serve/mqb_serve.cc`, `src/cli/b70_decode.cc` |
| the scorer of recorded tool calls, for a new format | `tools/toolcall/score.py` |

A new kernel comes with a test that holds it to a host reference before any model runs on it.

## Lints

Host tests that read the source. Each prints the file and the line.

| Test | Fails on |
|---|---|
| `model_names_lint` | a model's name in a file outside `src/model/`, or a header of a model's folder included in `src/mqb/`. A new model's name is added to its pattern |
| `embed_hashes_lint` | a settings file that is embedded and whose hash is not in the build |
| `kv_one_memory_lint` | a KV cache of a request's own beside the page pool |
| `kv_copier_lint` | a copy of a conversation made outside the copier |
| `kv_mnemosyne_door_lint` | a header of `src/mqb/mnemosyne` included past its one door |
| `requests_as_data_lint` | a model or a drafter that tells one request from several in its own code |
| `ubers_meer_exchange_lint` | a model that signals, waits for or copies another card's rows itself |
| `contract_loop_lint` | a loop whose body is a lone `contract_assert` |

## Tests a model gets by its name

The tests in `tests/golden/family_*_test.cc` take any model of the registry and its checkpoint as arguments. In
`tests/CMakeLists.txt` a model is a few variables and its name in the list the loop walks:

- `_family_<name>`: the checkpoint, two prompts of token ids, the second of thousands;
- `_judge_<name>`: pairs of prompt ids and CPU reference files, with `_2` and `_int8` variants where two cards or the
  int8 KV cache have references of their own;
- `_starts_<name>`, `_drafts_<name>`: the drafters a start is held for, and a drafter with its reference drafts;
- `_picture_<name>`: a folder of pictures' references;
- `_cards_<name>`: the numbers of cards, where they are not one and two.

| Test | Needs | Holds |
|---|---|---|
| `family_plan_<name>_test` | the checkpoint, no card | what a start takes of the cards, for every number of cards, prompt pass, KV form and request count, with a tower and without |
| `family_start_<name>_*_test` | the checkpoint, a drafter, no card | the memory a start counts for a drafter is what the drafter takes |
| `family_copy_<name>_*_test` | cards | several requests on one copy write what each writes alone; every verify list's rows have the one-row step's bits; the memory is what the plan names; drafts, save and restore |
| `family_copies_<name>_*_test` | cards | two copies in one process give the same bits, and host tables lie there once |
| `family_judge_<name>_*_test` | cards, references | the logits against the CPU reference in fp32 |
| `family_drafts_<name>_*_test` | cards, references | the drafts kept are as many as the reference drafter's |
| `family_media_<name>_*_test` | cards | image rows in a prompt |
| `family_picture_<name>_*_test` | cards, references | a chat with a real picture, from the file to the answer |

A CPU reference is made with `transformers` on the same checkpoint (`tools/oracle/`,
[14-golden-gate.md](14-golden-gate.md)).

A model also has tests of its own that need no card: its table of lists at every number of requests
(`tests/model/muse15/muse15_lists_test.cc`), and its plug-in under the card engine, the conductor and XMXCaesar on the stand-in
driver with the real checkpoint (`tests/model/muse15/muse15_card_test.cc`). The second finds a list that is missing, an argument
that is not bound and a crossing that does not meet, without computing anything.

## The checks, in order

1. **The build.** The settings file is read and held to the limits, and the table of tensors to its slots, while the program
   is compiled.
2. **Host tests** (`ctest -L host`). Among them: the shared components on the small test model, the settings of every
   model (`model_settings_test`) and the lints. A new shared behaviour the model needs is first added to the
   small test model and held there.
3. **The chat format**: its prompts against the reference's bytes or ids, its parser on recorded answers
   (`tests/mqb/chat/`)
4. **The plan**, with the checkpoint and no card: `family_plan_<name>_test`
5. **The lists and the plug-in** with no card: the model's lists test and card test, `family_start_<name>_*_test`
6. **The kernels**, on a card, each against its host reference.
7. **The copy**, on every number of cards the model runs on, both prompt passes: `family_judge_<name>_*_test`,
   `family_copy_<name>_*_test`, `family_copies_<name>_*_test`, `family_media_<name>_*_test`,
   `family_drafts_<name>_*_test`
8. **`b70-decode`**: the ids of a prompt against the reference's, with the drafter and without, then `--bench`
   ([18-development.md](18-development.md)).
9. **The server**: `tools/serve/determinism.py` ([19-reproducibility.md](19-reproducibility.md)).
