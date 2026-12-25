# llm-tool-call-activation-probe

Reads a language model's hidden states to see which tool it is about to call, and tests whether that is good enough to stop a wrong call before it runs.

## What I found

The tool choice is readable, but on its own it makes a poor safety gate. On the easy tool set, a word count of the request catches wrong calls as well as the hidden state or better. On the harder set the hidden state scores highest of the single signals, but most of that comes from understanding the request, and its gain over the simpler signals combined is within noise.

- On the easy tools, plain words win. The hidden state ranks the scratch GPT's wrong calls at 0.90 AUROC, and the words of the request alone reach 1.00. Copies of the GPT with random weights reach 0.80, 0.91 and 0.90, and none of the three is clearly worse than the trained one. On the same tools, neither Qwen model shows anything over the words either.
- On the look-alike tools, the hidden state is ahead but not proven. For Qwen 0.5B it scores 0.92, against 0.82 for the words and 0.63 for the model's own probability, and it does add to those two. But the same model reading the request with no tools in the prompt already scores 0.90. Added on top of all three, the hidden state gains 0.029, with an interval from -0.011 to +0.075. For Qwen 1.5B the gain is 0.038, from -0.006 to +0.083.
- The gate is expensive. At the threshold chosen beforehand it caught 192 of Qwen 0.5B's 229 wrong calls and blocked 43 of 299 right ones (14%). For Qwen 1.5B it caught 22 of 33 and blocked 45 of 254 (18%). The threshold was set to block at most 10%, so it did not carry over well to new wordings.
- What a wrong call looks like inside depends on the model. When Qwen 0.5B wrote the wrong look-alike tool, layer 15 pointed to the right one in 174 of 229 cases. In the scratch GPT the state mostly agreed with the mistake (49 of 81, against 30 for the right tool), and a gate cannot catch those.
- The hidden state should not overrule the model. Replacing the call would fix 174 and break 34 for Qwen 0.5B, and for Qwen 1.5B it would fix 19 and break 49.
- Steering works, but only late, and in Qwen it looks like raising the first word of the name. One push at the last layer switched 61% of requests in the 3.4M GPT, 89% in Qwen 0.5B and 86% in Qwen 1.5B. In both Qwen models a push that only raises the name's first token did at least as well (92% and 87%); in the GPT it did worse (43%). At half depth the push did nothing in Qwen: 12.9% and 1.5%, against 12.5% and 1.5% with no push.
- Steering also breaks output. After a last-layer push the GPT wrote a name that was not on offer 35% of the time, up from 21% with no push. For Qwen 1.5B that rose from 0% to 3.8%, while for Qwen 0.5B it fell from 6.4% to 0.8%.
- Random pushes of the same length did not steer. At their best they reached the target about 3 points more often than no push, but they did cause damage: in Qwen 0.5B, names not on offer rose from 6.4% to 13.3% at the last layer.

The layer, the thresholds and the combined signals were chosen on separate wordings. The numbers here come from test wordings that were used for no choice.

<!-- tables: made by `toolmri report` -->

**Reading.** Test wordings only, state taken just before the tool name.

| Model | Tools | Model writes the right tool | Hidden state points to it | Words alone | Same model, request only | Hidden state minus words | Hidden state minus request only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | 67.6% | 86.2% (layer 4 of 6) | 98.0% | 85.3% | -11.8 [-18.1, -5.9] | +0.9 [-5.5, +7.2] |
| Scratch GPT, tools it never saw | support12 | 0.0% | 50.3% (layer 2 of 6) | 70.1% | not run | -19.8 [-32.5, -5.2] | not run |
| Qwen2.5 0.5B, 4-bit | support12 | 51.9% | 83.5% (layer 15 of 24) | 70.1% | 72.6% | +13.4 [+1.9, +25.4] | +10.9 [+0.0, +21.9] |
| Qwen2.5 0.5B, 4-bit | home12 | 65.9% | 96.4% (layer 15 of 24) | 97.4% | 98.2% | -1.0 [-4.9, +2.6] | -1.8 [-4.4, +0.0] |
| Qwen2.5 1.5B, 4-bit | support12 | 88.2% | 78.1% (layer 16 of 28) | 70.1% | 70.8% | +8.0 [-2.4, +19.5] | +7.3 [-4.2, +19.1] |
| Qwen2.5 1.5B, 4-bit | home12 | 89.1% | 99.0% (layer 21 of 28) | 98.4% | 96.4% | +0.5 [-1.6, +2.6] | +2.6 [-0.5, +6.2] |

**Gate.** How well each signal ranks wrong calls above right ones (AUROC; 0.5 is a coin flip). The last column is the hidden state at a threshold set on dev wordings.

| Model | Tools | Wrong calls | Hidden state | Words alone | Same model, request only | Model's own probability | Gain from adding the hidden state to the other three | Wrong caught / right blocked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | 81 of 600 | 0.90 | 1.00 | 0.94 | 0.89 | +0.000 [+0.000, +0.000] | 64.2% / 12.1% |
| Scratch GPT, tools it never saw | support12 | 0 of 0 | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls |
| Qwen2.5 0.5B, 4-bit | support12 | 229 of 528 | 0.92 | 0.82 | 0.90 | 0.63 | +0.029 [-0.011, +0.075] | 83.8% / 14.4% |
| Qwen2.5 0.5B, 4-bit | home12 | 110 of 363 | 0.99 | 1.00 | 1.00 | 0.74 | +0.000 [+0.000, +0.000] | 98.2% / 9.9% |
| Qwen2.5 1.5B, 4-bit | support12 | 33 of 287 | 0.88 | 0.77 | 0.79 | 0.85 | +0.038 [-0.006, +0.083] | 66.7% / 17.7% |
| Qwen2.5 1.5B, 4-bit | home12 | 18 of 189 | 1.00 | 1.00 | 0.99 | 0.81 | +0.000 [+0.000, +0.002] | 100.0% / 14.6% |

**Steering.** Share of requests where the model wrote the tool it was pushed towards. Every push has the same length.

| Model | Tools | Layer | No push | Tool difference | Output direction | Random direction | Name not on offer after the push |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | middle (3) | 3.6% | 29.2% [21.2, 37.9] | 32.2% | 3.6% | 38.8% (was 21.4%) |
| Scratch GPT, 3.4M | home12 | last (6) | 3.6% | 61.2% [43.9, 77.7] | 43.2% | 3.6% | 34.7% (was 21.4%) |
| Qwen2.5 0.5B, 4-bit | support12 | middle (12) | 12.5% | 12.9% [9.8, 15.9] | 11.7% | 13.3% | 6.8% (was 6.4%) |
| Qwen2.5 0.5B, 4-bit | support12 | last (24) | 12.5% | 89.0% [83.7, 94.7] | 92.4% | 13.3% | 0.8% (was 6.4%) |
| Qwen2.5 1.5B, 4-bit | support12 | middle (14) | 1.5% | 1.5% [0.0, 3.8] | 1.5% | 1.5% | 0.0% (was 0.0%) |
| Qwen2.5 1.5B, 4-bit | support12 | last (28) | 1.5% | 86.4% [78.8, 93.2] | 87.1% | 4.5% | 3.8% (was 0.0%) |

**What training adds.** The same reading with other weights, home12 test wordings.

| Scratch GPT variant | Writes the right tool | Right when made to choose | Last layer points to it | Words alone |
| --- | --- | --- | --- | --- |
| gpt-full | 67.6% | 82.4% | 87.6% | 98.0% |
| gpt-lora | 50.9% | 63.4% | 75.3% | 98.0% |
| gpt-pretrained | 0.0% | 27.7% | 63.9% | 98.0% |
| gpt-random-0 | 0.0% | 29.2% | 58.9% | 98.0% |
| gpt-random-1 | 0.0% | 28.4% | 66.1% | 98.0% |
| gpt-random-2 | 0.0% | 24.7% | 61.7% | 98.0% |

<!-- end of tables -->

Every layer, signal and interval is in [results/RESULTS.md](results/RESULTS.md). [docs/scan.html](docs/scan.html) is a single self-contained page; download it and open it to see single requests layer by layer.

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup
make demo     # offline: the gate on real requests
make check    # lint, types, tests
uv run toolmri report  # rebuild every table and the scan page
```

`make demo` runs the 3.4M GPT live when [pytorch-gpt-tool-calling](https://github.com/alpeshrocks/pytorch-gpt-tool-calling) sits next to this folder with its trained checkpoints and `make results` has been run once. Otherwise it replays stored readings and says so.

Running the models again:

```bash
make capture  # exit code 3 means time is up; run it again to continue
uv run toolmri run --models qwen2.5-0.5b --path /folder/with/the/model
```

The Qwen models are read from the local Hugging Face cache at a pinned revision, or from `--path`. Nothing here downloads weights. `make results` needs the hidden states that `make capture` stores, while `uv run toolmri report` rebuilds the tables and the page from the files in `results/` alone.

## How it works

```mermaid
flowchart LR
    R[Request and offered tools] --> M[Model]
    M --> H[Hidden state just before the name]
    M --> W[Tool name it writes]
    E[Example requests per tool] --> V[One average state per tool]
    V --> C{Closest tool on offer}
    H --> C
    C --> G{Same as the name?}
    W --> G
    G -->|yes, clearly| Run
    G -->|yes, barely| Ask
    G -->|no, or not on offer| Stop
```

A tool vector is the average hidden state over example requests for one tool. The reading is the offered tool whose vector has the highest cosine similarity to the current state, and the gate compares that tool with the name the model wrote. Steering adds the difference between two tool vectors to the state, once, just before the name.

[DESIGN.md](DESIGN.md) explains the choices and lists the rules that were fixed before any model ran.

## How it was tested

- There are two sets of 12 tools. `home12` is what the scratch GPT was trained on, and `support12` has look-alikes such as `cancel_order`, `return_order` and `refund_order`. Every request offers 3 to 5 tools and always includes a look-alike.
- The data is split by wording: 387 wordings, filled with different values, and no wording is in two splits. Tool vectors come from one group, the layer and thresholds from a second, and scores from a third. Intervals resample whole wordings.
- The hash of every row was stored before any model ran, and a test checks it.
- The controls are shuffled labels, a word-count classifier trained on the same requests, the model's own probability of the name, random pushes of equal length, a push that only raises the first token of the name, and copies of the GPT that were never trained.
- Three checks were added after the first results. One reads the same model with no tools in the prompt, one lets the model write the whole call without a forced opening, and one uses the random-weight networks as a gate.

## Limits and failures seen

- The call opening is forced. Left to write freely, Qwen 0.5B made a call in only 12 of 72 test requests and Qwen 1.5B in 46 of 72. When they did, the name matched the forced one every time. The error rates here describe forced calls.
- The reader has help the model does not: it gets 14 to 64 example requests per tool, and the model gets none. This is not a fair contest between the two.
- The home tools are too easy for word counts, because rooms, music genres and currencies give the tool away. That set cannot show a benefit from hidden states, and it did not.
- Qwen 1.5B made few errors: 33 wrong calls on the support tools, from 20 wordings, and 18 on the home tools, from 12. It also ran on fewer rows per wording to save time.
- The Qwen models are small and quantised to 4 bits, which differs from the paper, and these sizes of Qwen2.5 are not in the paper either. A mismatch with its middle-layer results may come from the model, the precision, the tool names or the push strength.
- The scratch GPT cannot use tools it was not trained on. On the support tools it never once wrote an offered name in 576 test requests.
- Names with the same first word cannot be separated. Pushing the GPT between `set_timer` and `set_thermostat` failed 8 times out of 8, and the paper explains why.
- Random-weight copies were tested for the scratch GPT only, and it has one training seed.
- All the requests have one author, the coding assistant used to build this repository, and it knew the GPT's training phrases. The gate checks the tool name, not the arguments, and no tool is ever run.

## Credits

- The method is from Zekun Wu, Ze Wang, Seonglae Cho, Yufei Yang, Adriano Koshiyama, Sahan Bulathwela and Maria Perez-Ortiz, [Tool Calling is Linearly Readable and Steerable in Language Models](https://arxiv.org/abs/2605.07990) (2026). They also test a request-only encoder, an output-direction control and an error signal. The code here is written from the paper's text, not from its code.
- Earlier work on reading tool errors from hidden states: Healy et al., [Internal Representations as Indicators of Hallucinations in Agent Tool Selection](https://arxiv.org/abs/2601.05214), and Yeats et al., [The Calls are Coming from Inside the Model](https://arxiv.org/abs/2608.27750).
- The scratch GPT, its tokenizer and the twelve home tools come from [pytorch-gpt-tool-calling](https://github.com/alpeshrocks/pytorch-gpt-tool-calling), same author, MIT.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) weights by the Qwen team, 4-bit versions by mlx-community, Apache-2.0. Not included here.

MIT licence.
