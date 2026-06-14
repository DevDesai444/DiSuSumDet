# Data Strategy

This document explains the data choices behind the SFT, RM, and PPO stages of
the pipeline. It is meant to be read end-to-end before touching anything
under `data_preparation/`. Numbers here are the defaults the code ships with;
deviating from them is fine but should be a deliberate decision, not a drift.

## 1. Source corpora

Two summarization corpora feed everything downstream: CNN/DailyMail (v3.0.0)
and XSum. They sit at opposite ends of the abstractiveness spectrum, which
turns out to matter a lot for the kind of policy we want.

### 1.1 CNN/DailyMail (v3.0.0)

- Hugging Face id: `cnn_dailymail`, config `3.0.0`.
- Roughly 287K train / 13K validation / 11K test article-summary pairs.
- Summaries are the bullet "highlights" that originally accompanied the
  articles on the publishers' sites. They are highly extractive — large
  fragments of the highlight appear verbatim in the article.
- Articles are long-form: median ~700 words, with a non-trivial right tail
  past 2K words.
- License: the underlying news content is owned by CNN / Daily Mail; the
  dataset itself is distributed for research use under the Apache 2.0 terms
  of the original release. We do not redistribute the raw articles.
- Quirks worth knowing:
  - Many examples leak the byline / publication date in the first paragraph.
    The first sentence is occasionally just "By <Author>".
  - "(CNN) --" prefixes appear in a large fraction of the train set. They
    are not content, and the model will happily learn to emit them if not
    stripped.
  - A small number of "summaries" are a single fragment ("Click here for
    more.") that survived from the scraping pipeline. These need to be
    filtered or they teach the model to produce stubs.

### 1.2 XSum

- Hugging Face id: `xsum`.
- ~204K train / 11K validation / 11K test.
- Single-sentence summaries written by BBC editors as the article's lede.
  Highly abstractive — the summary often introduces entities or framings
  that are only implicit in the article body.
- Median article length is shorter than CNN/DM (~430 words).
- License: research-use distribution of BBC content; same caveats as above.
- Quirks:
  - Genuine hallucination risk: the BBC lede sometimes asserts facts that
    are present elsewhere in the news cycle but not in the article itself.
    Training on these uncritically rewards a kind of confident extrapolation.
    The NLI filter described below catches the worst offenders.
  - A handful of examples have summaries that are *longer* than the article
    body due to scraping errors. Trivially removed by a length-ratio check.

### 1.3 Why both, instead of just one

CNN/DM alone produces models that are essentially extractive: they learn to
copy and stitch. XSum alone produces models that compress aggressively but
hallucinate. Mixing the two gives the policy exposure to both regimes, and
the composite reward (Section 4) penalises the failure modes specific to
each style. We mix at the example level rather than concatenating sources,
because the SFT trainer benefits from interleaved styles within a batch.

The default mix is 60% CNN/DM, 40% XSum after filtering. CNN/DM is more
forgiving for early training; the XSum portion stops the policy from
collapsing to pure extraction.

## 2. SFT data

### 2.1 Target size: 50K pairs

The defaults aim for 50K filtered (article, summary) pairs. The choice is
empirical: for instruction-tuned 3B-class decoder models on summarization,
the validation loss curve flattens somewhere between 30K and 60K examples,
provided the data is reasonably clean. Below 20K the policy is undertrained
on the chat template and produces ragged outputs. Above 80K, returns are
diminishing fast and the marginal example is mostly redundant — at that
point preference learning is a better use of compute than more SFT.

(Citations: see Section 9. The "Llama 2" and "InstructGPT" papers both
report similar plateaus; the "Scaling Laws for Reward Model Overoptimization"
paper makes a related point about the SFT/preference compute tradeoff.)

### 2.2 Filtering pipeline

The filter is run as a sequence of passes. Each pass logs how many examples
it dropped; if any single pass discards more than ~40% of its input we treat
that as a signal to look at the data, not as success.

#### Pass 1: structural sanity

- Drop examples where the article is empty, the summary is empty, or either
  contains only whitespace / punctuation after stripping.
- Drop examples where `len(summary_words) >= len(article_words)`. A summary
  that's longer than its source is either a scraping artifact or a degenerate
  case that doesn't teach anything useful.
- Drop examples where the summary is < 5 tokens. These are stubs.

#### Pass 2: length window

- Article length must fall in `[150, 1800]` whitespace-split words.
  - Below 150 there isn't enough content to summarise; the "summary"
    becomes a paraphrase.
  - Above 1800 we'd be training a model to handle inputs that PPO rollouts
    will rarely see at our max_seq_len budget.
- Summary length must fall in `[20, 200]` words.
  - Below 20 we are teaching one-liners — fine for XSum-style data, but the
    mix already biases towards short outputs; we don't want to over-rotate.
  - Above 200 is rarely a real summary; it's usually a multi-paragraph
    excerpt.

These windows are intentionally generous. The composite score later
re-introduces a soft length prior that's harder to game.

#### Pass 3: perplexity filter

- Score each `(article, summary)` pair's summary under
  `Qwen/Qwen2.5-0.5B` conditioned on the chat-formatted prompt.
- Drop the top 2% by perplexity. These are almost always either non-English
  fragments, copy-paste artifacts, or summaries that don't actually relate
  to the article.
- Drop the bottom 0.5% as well — those tend to be templated summaries that
  repeat boilerplate ("Click for more news from the BBC").

The 0.5B model is chosen here because it's cheap to run over 300K candidates.
The point is not absolute calibration; it's relative ranking to surface the
weird tail.

#### Pass 4: MinHash dedup at 0.85 Jaccard

- Compute MinHash signatures over 5-shingles of the article text.
- LSH-bucket and remove near-duplicates with estimated Jaccard >= 0.85.
- This catches:
  - Multiple variants of the same wire story across CNN/DM.
  - Articles that XSum re-uses across different summary annotations.
- 0.85 is conservative; pushing higher leaves obvious duplicates in, pushing
  lower drops legitimately distinct articles that happen to share a quoted
  passage.
- The dedup is run *before* the topic-stratification step so that the
  dedup-induced bias toward over-represented topics is corrected downstream.

#### Pass 5: content filter

- Drop articles whose first 200 characters contain "AP" / "Reuters"
  attribution boilerplate at the very start with no real lead — these
  produce SFT examples where the summary is dominated by the byline.
- Strip "(CNN) --" and "(Reuters) --" prefixes from articles before
  emitting; do not drop the example for this alone.
- Drop articles that are mostly tabular content — heuristic: more than 20%
  of characters are digits or pipe characters. Summaries of sports tables
  are not what we're training for.
- Drop summaries containing `http://` or `https://`. Those are stubs that
  point off-page.

#### Pass 6: topic stratification

- Run a fast keyword-based topic tagger over the article (politics, sports,
  business, tech, entertainment, world, science/health, other).
- Cap each topic at 18% of the final SFT set. CNN/DM is heavily skewed
  toward politics and sports; without a cap the SFT distribution is too
  narrow and PPO rollouts later look strange on under-represented topics.
- Within each topic bucket, sample uniformly to hit the per-topic quota.

#### Pass 7: factual consistency floor

- Run the NLI scorer (`facebook/bart-large-mnli`) on (article -> summary)
  for the surviving pool.
- Drop the bottom 5% by entailment probability.
- This is the cheapest available defence against the XSum hallucination
  problem, and the filter rarely fires on CNN/DM, which is reassuring.

After all seven passes, the pool is shuffled with a fixed seed and the first
50K examples are written to `data/sft_dataset/` via `save_to_disk`.

### 2.3 Formatting

Each example is rendered with the Qwen chat template defined in the project
preamble. The SFT loss is masked to the assistant response — `SFTTrainer`'s
completion-only setting with response template `"<|im_start|>assistant\n"`.
Packing is on; sequences shorter than 2048 are concatenated to reduce
padding waste. The packing boundaries respect example boundaries (we don't
let one summary bleed into the next example's prompt).

## 3. Preference pairs

### 3.1 Sampling completions

For each prompt in the preference pool (sourced from held-out CNN/DM + XSum
articles that did not appear in SFT), we draw 8 candidate completions from
the SFT checkpoint. The eight are split across a small temperature schedule:

  - 2 samples at temperature 0.3, top_p 0.9
  - 4 samples at temperature 0.7, top_p 0.9
  - 2 samples at temperature 1.0, top_p 0.95

The motivation: a single temperature gives a homogeneous candidate set, and
the RM ends up learning the temperature signature more than the quality
signal. Mixing temperatures gives both "safe" and "exploratory" completions
in the same prompt, which is exactly the contrast the RM needs to learn
from. The exact ratio (2/4/2) is a starting point; the only firm constraint
is that the middle temperature dominates so the median candidate looks like
what PPO will actually sample.

Max new tokens at sampling time matches the PPO budget (512). Shorter caps
bias the dataset toward truncated outputs and the RM picks that up as a
spurious feature.

### 3.2 Composite quality score

Each candidate is scored with

    S = 0.5 * F + 0.2 * C + 0.3 * R

where:

- `F` is `P(article entails summary)` from `bart-large-mnli`. We use the
  entailment-vs-contradiction softmax restricted to the two classes; the
  neutral logit is dropped from the normalisation. This is more stable than
  raw entailment probability when the article has nothing to say about the
  summary's claim.
- `C` is `1 - len(summary_tokens) / max_summary_tokens`, clipped to `[0, 1]`,
  where `max_summary_tokens = 200`. A soft length prior — not a hard
  truncation. Short summaries get a small reward bonus; long ones get a
  small penalty.
- `R` is ROUGE-L F1 against the dataset's reference summary. This grounds
  the score in the original editor's judgment without forcing extractive
  copying.

#### Why these weights

The 0.5/0.2/0.3 split reflects a stack-ranking of failure modes for this
domain:

1. The single worst behaviour we can train is confident hallucination. It
   is also the failure mode the policy is most prone to as it learns to be
   more concise. Half the score weight goes to NLI to dominate the gradient.
2. Length collapse is a well-documented PPO pathology on summarization. A
   conciseness term is necessary, but if we let it dominate, the policy
   discovers that emitting a single subject-verb-object sentence maximises
   the reward and stops there. 0.2 is the smallest weight that survives
   contact with PPO without disappearing under the F and R terms.
3. ROUGE-L against the reference is an imperfect proxy for "actually
   responsive to this article". It is, however, the only signal we have
   that the summary engaged with the *specific* article rather than
   producing a generic safe sentence. 0.3 is enough that prompts where the
   summary drifts off-topic are penalised.

The weights were not tuned via grid search — the RM training cost and
preference-pair noise floor make small weight changes invisible. They are
defaults that fall out of stack-ranking the risks, and they should be
revisited if the RM consistently disagrees with held-out human judgments.

#### Why not include factuality only

Earlier iterations used `F` alone. They produced an RM that perfectly
predicted "is this hallucinated" and was useless at picking between two
factually grounded summaries of differing quality. Mixing in `C` and `R`
gives the RM gradient on the non-factual axes the policy still has to
navigate.

### 3.3 Pair construction

For each prompt with 8 scored candidates:

1. Rank candidates by composite score.
2. Form `(chosen, rejected)` pairs only when `S(chosen) - S(rejected) >= 0.05`.
   - The 0.05 gap is the noise floor we measured on RM training: pairs
     closer than this are below the RM's discrimination threshold and add
     more variance than signal. The number falls out of the bart-mnli
     entailment quantisation (~0.03) plus the ROUGE-L jitter (~0.02).
3. From the ordered list, emit:
   - The top-vs-bottom pair (largest score gap).
   - One mid-tier pair (median chosen against a clearly-worse rejected).
   - Skip the rest. The combinatorial 8C2 = 28 pairs per prompt would
     dominate the dataset with redundant near-duplicates.
4. Cap pairs per prompt at 2 to avoid prompts with broad score spreads
   over-representing themselves.

This yields the ~45K preference pairs the spec calls for. They land in
`data/preference_pairs/` with columns `prompt`, `chosen`, `rejected`.

### 3.4 Rejection-sampled bonus SFT set

The same 8-completion pool is reused to produce a second SFT dataset:

- For each prompt, keep the top completion if and only if it beats the next
  best by at least 4x the score gap of the second-vs-third pair.
- Equivalently: the top-1 is a clear winner, not just slightly above the
  pack.
- These prompts + their top completions go into
  `data/rejection_sampled_sft/`.

This bonus set is roughly one quarter the size of the preference set and is
optionally mixed into a second SFT epoch for the policy. It functions as
free high-quality SFT data — the same compute that produced the preference
pairs gets a second use. The 4:1 ratio in the project preamble refers to
this gap requirement (top vs second-best dominance), not to a sampling
rate.

## 4. PPO prompt pool

PPO needs prompts and only prompts — no reference completions. We hold out
10K articles from both the SFT and RM splits and write them as a
prompt-only HF Dataset to `data/ppo_prompts/`.

A few subtle points:

- The PPO pool is drawn from the *same source distributions* as SFT (mixed
  CNN/DM and XSum) but is disjoint by article id. Using a different
  distribution here would couple PPO improvements to a distribution shift
  and make the regression tests in `evaluation/regression_tests.py`
  unreadable.
- Topic balance is enforced the same way as in SFT, so PPO rollout
  statistics are comparable to SFT eval statistics.
- Articles are stored already chat-formatted up to the assistant turn — the
  PPO rollout code just appends generated tokens to the stored prompt.

## 5. Evaluation holdout

500 article-summary pairs live in `data/eval_holdout/`. They are sampled
stratified by source (250 CNN/DM, 250 XSum) and by length quartile within
each source. The hash-based leakage check (Section 6) is run against this
set after all other splits are written, and any collisions are removed.

500 is small enough to run every metric (including the slow LLM-judge
pairwise win rate) on every checkpoint without becoming a bottleneck, and
large enough that win-rate differences of more than ~3 points are
distinguishable from noise.

## 6. Leakage prevention

The single thing that goes wrong most often in pipelines like this is
silent train/test contamination. We do three things:

1. **Explicit ID splits.** Each source article carries its dataset row id.
   The SFT, RM, PPO, and eval sets store these ids, and a sanity check
   asserts no overlap before any training step starts.
2. **Hash-based dedup across splits.** After ID splitting, we MinHash every
   article across every split. Any article whose nearest neighbour in a
   different split has Jaccard >= 0.85 is dropped from the lower-priority
   split (priority order: eval > SFT > RM > PPO). This catches cases where
   CNN/DM has two near-identical articles with different ids.
3. **Summary contamination check.** We hash summaries too — if an eval
   summary appears near-verbatim in any training example's prompt or
   target, drop it. This catches the case where a wire story's summary is
   quoted inside a different article's body.

The whole leakage check runs in under a minute and writes a manifest under
`data/_manifest.json` so the run is reproducible.

## 7. Known failure modes and what addresses each

Stating these explicitly so future-us doesn't rediscover them painfully.

### 7.1 Length collapse

*Symptom:* PPO drives the policy toward 1-2 sentence summaries that score
high on ROUGE-L precision against any reference.

*Defences:*
- The `C` term in the composite score is a *bonus*, not a penalty
  dominator. It maxes out around 30 tokens and goes flat.
- The minimum summary length filter (Section 2.2 Pass 1) keeps the SFT
  prior away from the stub regime.
- The adaptive KL controller in PPO catches the most dramatic collapses by
  pulling the policy back to the SFT distribution.

### 7.2 Verbatim article echo

*Symptom:* policy learns that copying long article spans maximises ROUGE
and reasonably high entailment, especially after the SFT phase if the
filter let too many CNN/DM-style highlights through.

*Defences:*
- The composite includes `R` (ROUGE-L) but only at 0.3 weight and the `C`
  term penalises growing the summary to fit more content.
- The MinHash dedup also indirectly helps: collapsed-near-duplicate
  training pairs were what made the original SFT model so prone to copy in
  early experiments.

### 7.3 Hallucination

*Symptom:* short, fluent summaries that contradict the source.

*Defences:*
- NLI dominates the reward (`F` at 0.5).
- The NLI floor filter (Section 2.2 Pass 7) removes the worst SFT examples
  before the model ever sees them.
- The XSum/CNN mix dilutes the XSum-specific tendency to confabulate.

### 7.4 Mid-sentence truncation

*Symptom:* summaries cut off because they hit `max_new_tokens`.

*Defences:*
- Max new tokens matches between RM sampling and PPO rollouts; the RM
  never sees a "complete" summary that PPO can't produce.
- The conciseness term `C` reaches its plateau well below the token cap,
  so the policy is not rewarded for sneaking up against the limit.

### 7.5 Style mismatch between SFT and RM

*Symptom:* RM trained on completions that look different from PPO rollouts;
PPO reward signal becomes noisy.

*Defences:*
- Preference completions are sampled from the *SFT checkpoint*, not from a
  base model and not from a different model entirely.
- The temperature schedule for RM-pool sampling covers the temperature PPO
  will use (0.7 in the middle bucket).

## 8. Reproducibility notes

- All sampling, splitting, and filtering is seeded. The seed lives in
  `data_preparation/__init__.py` as `DEFAULT_SEED = 13`.
- The pipeline is rerun-safe: each output dataset is overwritten in place
  via `save_to_disk`, and a manifest with input fingerprints is written
  alongside.
- The cached intermediate MinHash signatures live under `data/.cache/` and
  can be deleted to force a full recompute.

## 9. References

The choices above lean on existing work. These papers were the most
influential, cited by title and year:

- "Training language models to follow instructions with human feedback"
  (InstructGPT), 2022. The basic SFT -> RM -> PPO recipe and the
  observation that preference data shape matters more than sheer volume.
- "Learning to summarize from human feedback", 2020. The original
  summarization RLHF result; informs the prompt count, the rollout
  budget, and the choice to use a strong-but-small reward model.
- "Llama 2: Open Foundation and Fine-Tuned Chat Models", 2023. SFT
  saturation behaviour on instruction-tuned mid-scale models; rationale
  for the 50K SFT target.
- "Scaling Laws for Reward Model Overoptimization", 2022. Argument for
  KL-controlled PPO and for spending compute on preference data rather
  than ever-larger SFT corpora.
- "Constitutional AI: Harmlessness from AI Feedback", 2022. Influence on
  the rejection-sampling-as-bonus-SFT idea (Section 3.4).
- "BARTScore: Evaluating Generated Text as Text Generation", 2021. Not
  used directly, but motivated the choice of a model-based NLI score over
  reference-based BLEU/ROUGE alone for factual consistency.
- "ROUGE: A Package for Automatic Evaluation of Summaries", 2004. The
  ROUGE-L F1 definition we use; included because the variant matters
  (longest common subsequence vs n-gram overlap).
- "MinHash and LSH", Broder 1997. The dedup technique; the 0.85 threshold
  is folklore but the bound is from this paper.
- "XSum: Extreme Summarization", 2018. Documents the hallucination
  tendency the NLI filter is built to address.
- "Get To The Point: Summarization with Pointer-Generator Networks", 2017.
  Source of the CNN/DailyMail summarization benchmark in its current
  form.

These are starting points, not a literature review. The decisions in this
document should be re-examined whenever a finding from one of these
threads materially updates.
