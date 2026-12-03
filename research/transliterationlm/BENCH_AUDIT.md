# Benchmark audit (session 19) - "are these numbers true?"

Short answer: **the numbers are real, reproducible arithmetic, but several of them are NOT fair head-to-head comparisons.**
Nothing was invented or edited by hand. But the headline gaps (for example 100 vs 21, or 90.6 vs 52.1) are mostly caused by how the tests were built, not only by model quality.
The only fair, neutral numbers are the ones marked HIGH or MEDIUM trust in `charts/all_in_one.png`.

## What was checked (all re-runnable, CPU only)

| Check | Result |
|---|---|
| Re-score every system from raw prediction files (`score.py`) | Numbers reproduce exactly. |
| Is the test material inside our shipped dictionary (`artifacts/lex_ne.tsv`, 146k words)? | **Everyday words: 53.9% of answers are in it. Unseen words: 100%. Byakaran words: 96.2%. Sentence sets: 94-98% of words.** So "unseen" is not unseen for the shipped app. |
| Is the test material inside our hand-made override table (`direct_ne.tsv`, 752 entries)? | **44% of Byakaran-word spellings and 81.5% of Byakaran-47 sentence words are literal entries.** Byakaran-47 = 100% is therefore a regression test, not a measurement. |
| Who made the typed (Roman) side? | `unseen-ne`, `real-1000`, `chat-templates-600`: produced by **our own romaniser**, i.e. the model learned the exact same typing style. Other systems never saw it. |
| Competitor harness bugs | **Found and fixed two** (below). |
| Brand-new blind test | **Built: `fresh_bench.json`, 78 sentences, hand-written in this session, after all training and tuning, zero collisions with `eval/` and `data/gold_synth/`.** |

## Two bugs that made OTHER systems look worse (fixed, charts regenerated)

1. **Google Input Tools only converts the first clause when the text has a comma.** 133 of the 1,000 "real text" sentences were cut short. Re-queried clause by clause (`fix_google_clauses.py`): Google real-1000 exact 6.7% -> **7.8%**, WER 33.9% -> **27.0%**. Raw old answers kept in `preds_raw_google_wholesentence.json`.
2. **Gemma models never stopped generating** (outputs like `दर्शनमध्ये दर्शनमध्ये दर्शनमध्ये`). A keyboard uses one word, so we now score the first word of every answer for every system. Gemma-270M everyday words 11.3% -> **18.6%**, unseen 13.3% -> **27.8%**. Gemma-50M still looks broken (9.6%) and should be treated as **unreliable**, not as proof that small models are bad. Gemma and mT5 **sentence** scores are removed from the charts because word-by-word decoding is not valid for them (a GPU re-run is needed to fix).

The headline "we beat Gemma-270M" is still true on these tests, but the margin is smaller, and Gemma is a general 22-language model not tuned for Nepali typing.

## The honest numbers

**Blind fresh-78 (HIGH trust, 78 sentences, exact sentence match; confidence interval about +/-11 points):**

| System | exact | WER | exact, spelling-variant tolerant |
|---|---|---|---|
| Ours, shipped app | **46.2%** | 13.6% | 56.4% |
| Ours, all test words deleted from dictionary (harsh floor) | 19.2% | 24.3% | 29.5% |
| Ours, neural core only | 6.4% | 50.5% | 6.4% |
| Google Input Tools | 5.1% | 54.2% | 9.0% |

Why not simply "we win by 9x"? Because (a) my references follow Nepal Pragya spelling and **joining rules** (`तिमीले`, `बहिनीले` joined), which Google and the open models do not attempt - it is our product's purpose, but it is a different goal than Google's; (b) the shipped app's dictionary covers 98.5% of the words I used, which is realistic for everyday Nepali but is a real advantage; (c) 78 sentences is small.

**Neutral word benchmark (third-party spellings, MEDIUM trust), exact match top-1:**
Ours shipped 67.8 | Ours with test words removed 57.9 | Ours neural core 63.1 | **Aananda-giri 58.4** | Google 34.0 | Gemma-270M 18.6.
So against the best open model the fair result is **roughly a tie (57.9 vs 58.4) without our dictionary, and about +9 points with it.** Not a landslide. Google's low score is mostly spelling-convention (it writes `दर्शकहरु`, the reference has `दर्शकहरू`); on the spelling-tolerant "skeleton" metric Google is 42.4 vs our 72.8 - still far behind.

**Hand-written chat-113 (MEDIUM):** ours 77.9, neural-only 31.9, Aananda 30.1, Google 21.2. Our neural core and Aananda are statistically tied (n = 113, +/-8 points).

## Defect found in our own product

The shipped engine writes `छौं` / `गयौं` (anusvara) while Pragya spelling and our own gold data use `छौँ` / `गयौँ` (chandrabindu). This alone causes many "wrong" sentences in the fresh-78 test (spelling-tolerant score 56.4% vs strict 46.2%). It is a real spelling-standard bug, listed as the first fix in `TRANSLITERATION_STATUS.md` (Session 19).

## What you can safely say in public

- "On a small blind test of 78 new sentences, the shipped app got 46% of whole sentences exactly right under strict Pragya spelling, versus 5% for Google's keyboard on the same test. Google does not target Pragya spelling or word-joining." (include n=78)
- "On third-party everyday words, our neural core alone is about level with the best open Nepali model (58 vs 58%), and the full app, with its dictionary, scores 68%."
- "The model is tiny: 5.4 million parameters, 9.4 MB, converts on-device in a browser (the web page still fetches a runtime library and fonts from CDNs on first load)."

## What you must NOT say

- "We beat everything by a huge margin" or quote 100% / 90.6% / 96.2% as accuracy. Those are tuned or in-dictionary tests.
- "Our model beats 270M-parameter models because it is smarter". It is a different, specialised kind of system (dictionary + small model); size is not the comparison that matters.
- "Google's keyboard is bad". It is a general multi-purpose keyboard being graded on a spelling standard it does not claim.

## Not done (needs a live GPU, none available this session)
Aananda and Gemma were **not** run on the fresh-78 set (no torch/GPU here). The MoLab GPU box returned HTTP 410 (terminated). No weights were touched.

## Note on the "test words banned" bars
On real-1000 and chat-templates the banned variant scores *below* the neural core alone (12.2 vs 36.6). The hybrid is tuned to lean on its dictionary, so deleting every test word leaves it worse than its own neural core. That makes this bar a stress test of dictionary dependence, not an estimate of real-world accuracy. The real answer for text full of ordinary words lies between the "banned" bar and the "shipped" bar; the blind fresh-78 test (98.5% of its words are in the dictionary) is the best single estimate for everyday chat.


## Update (session 20)
A neutral, frozen, third-party-checked benchmark now exists: `eval/neutral/RESULTS.md`. Prefer it over every chart in this folder.
