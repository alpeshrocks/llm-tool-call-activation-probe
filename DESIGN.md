# Design

## The question

Wu et al., "Tool Calling is Linearly Readable and Steerable in Language Models"
([arXiv:2605.07990](https://arxiv.org/abs/2605.07990), v4), average a model's hidden state over a
few requests per tool. The closest average predicts the tool, and the difference between two
averages pushes the model from one tool to the other.

What the paper already covers, so this repository does not claim it:

- Twelve instruction-tuned models, 270M to 27B parameters. The main steering table uses the eight
  from 4B up. The four smaller ones are included as a size comparison.
- A comparison with a sentence encoder that sees only the request. It reads the label about as
  well as the hidden state.
- The gap between the two closest tool vectors as an error signal on BFCL (AUROC 0.74 to 0.79 on
  10 to 19 errors per model). The authors show that most of that ranking comes from which tool
  lists have example requests.
- Replacing flagged calls with the tool the hidden state points to, which lowered BFCL accuracy.

What is asked here instead:

1. Does the effect survive in a 3.4M-parameter model, about 80 times smaller than the paper's
   smallest?
2. When the model is wrong, does its hidden state point to the right tool or to the wrong one it
   is about to write? A gate that compares the two can only work in the first case.
3. Does the hidden state catch wrong calls that the words of the request, or the model's own
   probability, would not?

## Rules fixed before any model output was seen

The wordings, the split and these rules were written first. `results/frozen.json` holds the hash
of every row, and a test compares it with the code on each run.

- Tool vectors and the word reader are fitted on `seen` and `fit` wordings.
- The gate layer and all thresholds are chosen on `dev` wordings.
- `test` wordings are only scored.
- The gate reads the state just before the tool name. The end of the prompt is reported too.
- The gate layer is the one that best ranks wrong calls on `dev`. With fewer than 10 wrong dev
  calls, it is the layer with the best reading accuracy on `dev`.
- The threshold blocks at most 10% of right calls on `dev`.
- Fewer than 10 wrong test calls means no ranking is claimed.
- Calls that name a tool that was not on offer are counted apart. A plain name check stops them.
- Steering uses strength 1, the paper's formula with no tuning. 0.5 and 2 are listed in the full
  results as a sensitivity check. The "middle" layer in the summary is the one at half depth.

## Added after the first results

The first Qwen 0.5B run showed the hidden state pointing to the right tool on most wrong calls.
Three checks were added after the first results, so they were not planned in advance:

- **Same model, request only.** The request is read with no tools in the prompt, from the last
  token or as a mean over the request, at the setting that does best on `dev`. If this is as good
  as the full prompt, the hidden state is a good sentence embedding and says little about the
  choice between tools.
- **Free writing.** The model writes the whole call without the forced opening, using mlx-lm's own
  generator. This shows whether the forced opening, or this repository's cache handling, changes
  which tool is named.
- **Random-weight networks as a gate.** They were first used only as readers. They now also judge
  the trained GPT's calls, each at its own best `dev` layer.

The amount of data for Qwen 1.5B was also cut, to 4 rows per support wording and 2 per home
wording. That was decided from the running time, before any Qwen result was looked at.

## Choices

**Split by wording.** Each request comes from a wording with slots. If rows were split at random,
the same sentence with another city would be in both halves and any reader would look good. All
rows of one wording share a split, and intervals resample wordings rather than rows.

**Look-alikes always on offer.** Every request offers its look-alike tool, for example `read_file`
next to `list_files`. Guessing the topic is then not enough. Half of the home test wordings borrow
a cue word that the scratch GPT's training data used for a different tool, such as "Remind me" for
a to-do item. That makes the model fail often enough to measure a gate. It also means the error
rate here says nothing about everyday requests.

**The word reader is a rival, not a formality.** It is a logistic regression on words and word
pairs, trained on the same rows as the tool vectors. A second version uses the same
nearest-average reader as the hidden states, so only the features differ. Numbers become `#`.

**Never-trained copies of the network.** Three randomly initialised copies of the scratch GPT are
read in the same way. A random network still mixes the request tokens into its last state, so some
accuracy there comes from the request, not from anything learned.

**One interface, two back ends.** `Backend` has four operations: build a prompt, observe, write
names under edits, and return output rows. The scratch GPT back end is an inference-only copy of
the model code in PyTorch. It was compared with the original on 40 requests: the same token ids,
the same tool names, and logits within 0.00002. The MLX back end runs Qwen2-shaped models from a
local folder and never downloads.

**Cached states.** Each model runs once. States go to `.cache/`, which git ignores, and every
analysis reads from there. Raw model output and per-request readings are in `results/`.

**One prefill for many pushes.** The push is applied at the last prompt token. Everything before
it is the same for all conditions, so the MLX back end computes it once and runs all pushes for a
request as one batch.

## Alternatives not taken

- **A trained probe as the main reader.** A linear classifier is reported per layer as a check.
  The paper's nearest-average reader stays the main one because it needs no training and its
  vectors are also the steering directions.
- **Picking the layer on test data.** The paper notes that its peak layers were chosen on the
  evaluated requests. Here a separate set of wordings chooses.
- **Scoring only the first token of a name.** `cancel_order` and `cancel_subscription` share one,
  so a first-token score would call a wrong switch a success. Full names are scored.
- **Running calls after steering.** Nothing is executed. Steering is measured on the tool name.

## With more time

- Other quantisation levels. The Qwen weights are 4-bit and the paper does not use those.
- More than one training seed of the scratch GPT.
- Requests written by several people. One author wrote all the wordings here.
- Wrong arguments. The gate looks at the tool name only.
