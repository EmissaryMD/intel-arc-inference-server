# Benchmarks

Measured speeds per model and setup: the figures the [README](../README.md#performance) quotes, and the detail behind
them. The test system is a PCIe 3.0 workstation with DDR4-2133 memory and two Intel Arc Pro B70 cards with peer-to-peer
between them; the Arc Pro B60 has [its own table](#arc-pro-b60).

**Prefill** is the model reading the prompt; **decode** is the model writing its answer. All figures are tokens per
second (t/s) unless a table says otherwise. `tp` splits every layer over two cards, `replica` runs one copy of the model
per card ([running on two cards](17-running-models.md#two-cards)).

- [Served decode, one request](#served-decode-one-request)
- [Served decode, several requests](#served-decode-several-requests)
- [The prompt pass](#the-prompt-pass)
- [Decode without a drafter](#decode-without-a-drafter)
- [d1-Omni-2B](#d1-omni-2b)
- [Arc Pro B60](#arc-pro-b60)
- [Reproducing these numbers](#reproducing-these-numbers)

## Served decode, one request

Measured through `b70-serve` with [BetterBench](https://github.com/GGZ14/BetterBench) 0.6.1 (corpus v1: 29 chat prompts
in 8 categories, up to 800 tokens each), its **standard** profile: sampled at temperature 0.7, top-p 0.95, top-k 20.
Thinking is off and the drafter is on (`--spec auto`). A category's figure is the median of its 20 measured requests
(100 for code, 20 in the DSpark and DSpine rows), decode only: the tokens after the first, over the time from the
first to the last. **Score** is BetterBench's weighted mix (code 0.3, reasoning 0.2, prose 0.15, JSON 0.15, file edits 0.1,
summaries 0.1).

### Mistral 5 Nano

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 158 | 168 | 190 | 199 | 129 | 158 | 118 | 136 | 163 |

The model drafts with its own MTP layer, inside the checkpoint.

### Muse Glimmer 1.5 30B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 184 | 221 | 254 | 242 | 93 | 259 | 74 | 132 | 241 |
| Two cards, `tp` | 291 | 334 | 393 | 418 | 168 | 382 | 116 | 152 | 361 |

### Qwen4-35B-A3B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 349 | 403 | 374 | 545 | 259 | 296 | 184 | 344 | 464 |
| Two cards, `tp` | 440 | 492 | 469 | 705 | 321 | 402 | 233 | 404 | 576 |
| Two cards, `tp`, W8A16 | 339 | 374 | 354 | 519 | 267 | 320 | 188 | 307 | 446 |

W8A16 is the high-precision export `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ`: every quantised linear is int8,
the routed experts included. It is 61 GB and runs on two cards, with the same int4 drafter. Its distance to the bf16
original, over 46 agentic contexts in fp32:

| Export | KL divergence | Same top token |
|---|---:|---:|
| W4A16 | 0.083 | 93.7 % |
| W8A16 | 0.020 | 97.0 % |

### Qwen3.8-Flash-Next

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 296 | 348 | 359 | 405 | 226 | 254 | 159 | 253 | 354 |

At the model's own sampling settings (temperature 1.0, top-p 0.95, top-k 20) with `--kv-cache int8`:

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 236 | 262 | 284 | 337 | 179 | 209 | 143 | 186 | 304 |

### Inkling 2 Mini

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 214 | 244 | 242 | 281 | 156 | 232 | 132 | 150 | 246 |
| Two cards, `tp` | 287 | 325 | 334 | 383 | 208 | 303 | 179 | 199 | 307 |
| One card, DSpark drafter | 141 | 152 | 201 | 183 | 94 | 153 | 93 | 106 | 140 |
| Two cards, `tp`, DSpark drafter | 187 | 207 | 252 | 253 | 127 | 192 | 115 | 129 | 210 |

The DSpark rows run `--spec mtp`, the drafter inside the model's own release; the others run DFlash 2.

### Qwen3.8-27B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 142 | 171 | 156 | 186 | 114 | 128 | 80 | 129 | 180 |
| One card, DSpine drafter | 142 | 168 | 212 | 230 | 87 | 102 | 58 | 123 | 170 |
| Two cards, `tp` | 217 | 259 | 260 | 301 | 163 | 189 | 113 | 192 | 273 |

The DSpine row runs `--spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound`, up to 15 drafts a
step; the others run DFlash 2.

## Served decode, several requests

BetterBench's concurrency sweep, greedy (temperature 0): 48 requests a level over the whole corpus, at most N at a time.
The figure is the total of all requests' tokens over the level's wall time. The server runs `--max-num-seqs 16` in the
rows with a 16-request cell and 8 in the others.

| Model | Setup | 1 request | 2 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Mistral 5 Nano | Two cards, `tp` | 166 | 243 | 316 | 381 | 444 |
| Muse Glimmer 1.5 30B | One card | 133 | - | - | 345 | - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 198 | - | - | 507 | 591 |
| Qwen4-35B-A3B | One card | 321 | 428 | 513 | 624 | - |
| Qwen4-35B-A3B | Two cards, `tp` | 406 | - | - | 795 | 857 |
| Qwen4-35B-A3B | Two cards, `replica` | 323 | 615 | 772 | 898 | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | 319 | 406 | 505 | 612 | - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 227 | 297 | 344 | 400 | 433 |
| Qwen3.8-27B | One card | 134 | - | - | 358 | - |
| Qwen3.8-27B | Two cards, `tp` | 194 | - | - | 483 | 522 |
| Qwen3.8-27B | Two cards, `replica` | - | - | - | - | 602 |
| Inkling 2 Mini | One card | 183 | - | - | 272 | - |
| Inkling 2 Mini | Two cards, `tp` | 254 | - | - | 388 | 414 |
| Inkling 2 Mini | Two cards, `replica` | - | - | - | - | 502 |

What one request sees, as medians at each level:

| Model | Setup | Decode per request at 1 / 8 / 16 | First token at 1 / 8 / 16, ms |
|---|---|---:|---:|
| Mistral 5 Nano | Two cards, `tp` | 205 / 69 / 41 | 113 / 207 / 305 |
| Muse Glimmer 1.5 30B | One card | 232 / 72 / - | 88 / 141 / - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 346 / 109 / 59 | 67 / 105 / 139 |
| Qwen4-35B-A3B, int8 KV cache | One card | 395 / 104 / - | 60 / 87 / - |
| Qwen4-35B-A3B | Two cards, `tp` | 502 / 132 / 76 | 50 / 69 / 89 |
| Qwen4-35B-A3B W8A16, int8 KV cache | Two cards, `tp` | 389 / 97 / - | 61 / 87 / - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 283 / 57 / 34 | 139 / 184 / 248 |
| Qwen3.8-27B | One card | 174 / 61 / - | 133 / 200 / - |
| Qwen3.8-27B | Two cards, `tp` | 261 / 84 / 42 | 114 / 156 / 160 |
| Qwen3.8-27B | Two cards, `replica` | - / - / 60 | - / - / 190 |
| Inkling 2 Mini | One card | 235 / 43 / - | 189 / 242 / - |
| Inkling 2 Mini | Two cards, `tp` | 336 / 61 / 29 | 130 / 164 / 166 |
| Inkling 2 Mini | Two cards, `replica` | - / - / 44 | - / - / 238 |

## The prompt pass

The prompt pass alone (`b70-decode --bench`: no drafter, no prefix cache). **int8** is the opt-in
`--prefill-backend l0-int8` pass with `--kv-cache int8` (Muse Glimmer 1.5 keeps its own cache format and takes the first
flag alone); **bf16** is the default pass, and the only one of Mistral 5 Nano.

| Model | Setup | Pass | 4k prompt | 32k prompt |
|---|---|---|---:|---:|
| Mistral 5 Nano | Two cards, `tp` | bf16 | 7,223 | 7,274 |
| Muse Glimmer 1.5 30B | One card | bf16 | 2,177 | 1,912 |
| Muse Glimmer 1.5 30B | One card | int8 | 3,814 | 3,073 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | bf16 | 4,056 | 3,678 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | int8 | 6,991 | 5,726 |
| Qwen4-35B-A3B | One card | bf16 | 11,101 | 9,915 |
| Qwen4-35B-A3B | One card | int8 | 12,905 | 11,990 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 16,344 | 17,914 |
| Qwen4-35B-A3B | Two cards, `tp` | int8 | 18,578 | 20,657 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 12,616 | 14,568 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | int8 | 16,792 | 19,246 |
| Qwen3.8-Flash-Next | Two cards, `tp` | bf16 | 6,422 | 6,995 |
| Qwen3.8-Flash-Next | Two cards, `tp` | int8 | 7,691 | 8,882 |
| Inkling 2 Mini | One card | bf16 | 5,941 | 5,024 |
| Inkling 2 Mini | One card | int8 | 6,275 | 5,172 |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 8,216 | 8,048 |
| Inkling 2 Mini | Two cards, `tp` | int8 | 11,017 | 10,086 |
| Qwen3.8-27B | One card | bf16 | 2,173 | 1,782 |
| Qwen3.8-27B | One card | int8 | 3,449 | 2,885 |
| Qwen3.8-27B | Two cards, `tp` | bf16 | 3,852 | 3,337 |
| Qwen3.8-27B | Two cards, `tp` | int8 | 6,513 | 5,329 |

The context is sized for the prompt: `--max-len 65536` for W8A16's bf16 row, `--max-len 131072` for Mistral 5
Nano, whose run holds the 120k prompt too, and `--max-len 33280` for the others. A larger context can plan narrower prompt chunks and read a little slower: on two cards Qwen4-35B-A3B takes
8192-row chunks up to a 98k context and 4096-row chunks above it.

Longer prompts on Inkling 2 Mini:

| Setup | Pass | 16k prompt | 64k prompt |
|---|---|---:|---:|
| One card | bf16 | 4,808 | 3,838 |
| One card | int8 | 5,029 | 3,915 |
| Two cards, `tp` | int8 | 8,397 | 6,817 |

A 120k prompt on Mistral 5 Nano (two cards `tp`) reads at 6,753 t/s, and the answer after it decodes at 108 t/s without a
drafter.

A 1,039,547-token prompt on Qwen4-35B-A3B (two cards `tp`, `--kv-cache int8`) reads at 5,980 t/s, and the answer after
it decodes at 113 t/s without a drafter.

A short prompt on Qwen4-35B-A3B passes in 38.6 ms at 103 tokens on one card and 33.4 ms on two; on Qwen3.8-Flash-Next in
69.7 ms on two.

## Decode without a drafter

The next tokens after a prompt of the given length, `b70-decode --bench`, one request:

| Model | Setup | KV cache | 4k | 32k | 128k | 512k |
|---|---|---|---:|---:|---:|---:|
| Mistral 5 Nano | Two cards, `tp` | FP8 | 113 | 110 | - | - |
| Qwen4-35B-A3B | One card | bf16 | 144 | - | 132 | - |
| Qwen4-35B-A3B | One card | int8 | 149 | - | - | 125 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 191 | 181 | - | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 152 | 146 | - | - |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 116 | - | - | - |

## d1-Omni-2B

d1-Omni-2B generates nothing: a request is one prompt pass, and its answers are read at the question rows. The table is
the pass in milliseconds on one card, one question, the median of five passes:

| Pass | 200 tokens | 1k tokens | 4k tokens | 16k tokens |
|---|---:|---:|---:|---:|
| W8A8 (`--prefill-backend l0-int8`) | 7.1 | 17.9 | 89 | 577 |
| bf16 | 16.0 | 67.3 | 137 | 928 |

- With `head_ids` (scores for the options' tokens only), 200 tokens with 16 questions take 6.2 ms on the W8A8 pass.
- Requests that wait for the card share the next pass, up to 8 sequences. Each sequence's answers are bitwise those of a
  pass over it alone, on both passes.
- Agreement with an fp32 run of the model on 60 recorded requests (288 questions): 283 decisions are the same on the
  W8A8 pass, 285 on bf16.

## Arc Pro B60

One Arc Pro B60 in a host with 64 GB of RAM: Qwen4-35B-A3B with DFlash 2, a 131,072-token context, the int8 KV cache,
`--n-gram-location ram`, thinking off. The prompt pass is `--prefill-backend l0-int8` unless a row says `l0`.

| What | Result |
|---|---|
| Decode, prose | 126-160 t/s |
| Decode, code | 266-280 t/s |
| Decode at a 64k context | 112-175 t/s |
| Decode without a drafter | 116 t/s |
| Prompt, 4k (`b70-decode`) | 6,300 t/s, 0.65 s |
| Prompt, 16k | 5,500 t/s, 2.9 s |
| Prompt, 64k | 5,200 t/s, 12.3 s |
| Prompt, 110k, `l0` | 4,500 t/s, 24 s |
| Time to first token, short prompt | 0.07-0.12 s |
| VRAM in use | 21.05 of 23.91 GiB, every expert resident |

## Reproducing these numbers

Start the server for the row, wait until `GET /health` answers 200, then run the client with nothing else on the cards.

**Served decode** uses BetterBench (`pip install -e .` from its checkout, Python 3.10 or newer). BetterBench sends no
`chat_template_kwargs`, so a short wrapper turns thinking off on every request:

```sh
cat > bb_nothink.py <<'PY'
import sys
import betterbench.client as client
from betterbench.cli import main
_build = client._build_payload
def _payload(*args, **kwargs):
    p = _build(*args, **kwargs)
    p.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return p
client._build_payload = _payload
sys.exit(main())
PY
M=$(curl -s localhost:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
# one request, the standard profile
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --decode --out std.json
# several requests, greedy: the levels go up to the server's --max-num-seqs
echo '{"concurrency_levels": [1, 2, 4, 8]}' > levels.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --greedy --config levels.json --out all.json
```

The one-request figures are the combined decode and the categories of `std.json`; the several-request figures are the
aggregate t/s per level of `all.json`. Run the sweep once as a warm-up before the measured run, so that the first level
does not start on idle clocks.

**The prompt pass** takes one load for both lengths:

```sh
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280 --prefill-backend l0-int8 --kv-cache int8
```

The Qwen4-35B-A3B rows add `--n-gram-location ram`

`b70-decode --bench --prefill-length` runs one untimed prompt pass of the first length and its `--tg` tokens before the
timed ones. d1-Omni-2B takes `--prefill-length 200,1024,4096,16384`

The arguments per setup (`b70-serve` as in the README's [Run](../README.md#run) section):

| Setup | `b70-serve` and `b70-decode` arguments |
|---|---|
| Mistral 5 Nano | `urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound --parallel tp` |
| Muse Glimmer 1.5, one card | `meta-models/Muse-Glimmer-1.5-30B-INT4 --parallel 1` |
| Muse Glimmer 1.5, two cards | the same with `--parallel tp` |
| Qwen4-35B-A3B, one card | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1 --n-gram-location ram` |
| Qwen4-35B-A3B, two cards | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel tp` or `--parallel replica` |
| Qwen4-35B-A3B W8A16 | `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ --parallel tp` |
| Qwen3.8-Flash-Next | `urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --parallel tp --weights-cache <DIR>` |
| Inkling 2 Mini, one card | `thinkingmachines/Inkling-2-Mini --parallel 1` |
| Inkling 2 Mini, two cards | the same with `--parallel tp` or `--parallel replica` |
| Qwen3.8-27B, one card | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel 1` |
| Qwen3.8-27B, two cards | the same with `--parallel tp` or `--parallel replica` |

Several requests add `--max-num-seqs 8` or `--max-num-seqs 16`. Everything else stays at its default: `--spec auto`
takes the DFlash 2 drafter when it is downloaded, on Mistral 5 Nano the model's own MTP layer, and the server's `spec:` startup line names the drafter in use. On the
test system the default holds the n-gram table in host memory for Qwen4-35B-A3B on two cards. Qwen3.8-Flash-Next's rows with up to 8
requests hold it there too (`--n-gram-location ram`); with 16 it stays on the drive.
