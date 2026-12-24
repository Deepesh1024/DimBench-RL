# Drawing to CAD, round 3: more part types. Rules written before training

*Public copy, 24 December 2026. The text is as it was written before the results, but for one sentence that named the machine and its packing script. `set2` is `../tests/set2`; files named here that are not in this folder were only used on the way.*

24 December 2026, before any training sheet of this round was used and before any model saw the test drawings.

**Question.** Does training on five new part types teach the model to build them, does it keep the two old types, and can it build a type it
has never seen?

**Test sets**
- `test4`: 240 synthetic drawings, 40 each of slotted plate, flange, bushing, L-bracket, stepped block, and U-bracket. The U-bracket is in
  no training set. Seeds 83,000,000 to 83,000,239. Fingerprint of the drawings and true programs (sha256, `lock.py`):
  `fdc056ca04c1ca9897f4c03913c98e2c6ca0145343cab3ced76d7de7a794e48f`
- `set2`: the 120 blocks and shafts of round 2, on which version 2 gets 74 exactly right by the strict rule (78 by the soft one).

**Models.** Version 2 (public, trained on blocks and shafts) with its own question, and version 3 (version 2 trained further on this round's
data) with the new question. One greedy answer each, two views, fp16.

**Scores.** Detail: 1 for the right part, 0 for its plain stock (box or cylinder), for an empty answer, or worse. Exact: the
wrong material (extra plus missing) is less than 0.01% of the part. The earlier rule, detail of at least 0.99, is too soft: it passed 47 of 240
parts with a whole step left out. With the strict rule the right programs have at most 0.0006% and parts with a missing step at least 0.13%.
Real size and orientation; both solids are only moved to the same corner. Answers are built with the safe builder (`part4.py`); a program it
refuses scores 0. For version 2, refusals are also counted apart, because its answers may use other steps.

**What counts as success**
- H1: version 3 gets more parts exactly right than version 2 on the 200 test drawings of the five trained types (exact McNemar test, p < 0.05).
- H2: on `set2`, version 3 is not worse than version 2: at most 6 fewer exact parts (5 points).
- H3: on the 40 U-brackets, version 3 gets a higher mean detail than version 2 (paired sign-flip test, p < 0.05).

Each is reported whichever way it goes, by type, and apart for poor copies and inch sheets. The training is stopped by its time limit, not by
looking at test scores. If a drawing turns out to be wrong, both the score as registered and the corrected score are given.

## Added later on 24 December 2026, still before any training

**Why.** Version 2 was tried on its first real drawing, a pulley hub (Joshua Vasquez, CC BY), and failed: a 19 x 10 x 10 mm block instead of a
19 mm disc, detail 0. The drawing has three things that no training sheet had: a small round part with holes placed from the centre, a size
along the diagonal, and double circles on tapped holes. So a sixth trained type was added, `hub`, drawn that way: 1,250 training sheets,
seeds from 85,000,000. `test4`, `set2`, H1, H2 and H3 are unchanged. The new question now says "flange, hub or collar" where it said "flange",
and the time limit for training is 7 hours instead of 6.

- `test4hub`: 40 synthetic hubs, seeds 86,000,000 to 86,000,039, fingerprint `54433d8ba0aaf4d51f4fa431ae8ada64232f9b081b669a490bef2f81056c2b8b`
- H4: version 3 gets more of these 40 exactly right than version 2 (exact McNemar test, p < 0.05). Version 2 never saw such a part, so this only
  shows that the type was learned.
- `real1`: the pulley hub itself. It is one drawing and the new type was modelled on it, so its result is an example and not evidence that
  the model can read real drawings. That needs real drawings that nobody looked at while the training sheets were made.

## Mirrored views, found on 24 December 2026, still before any training

On first-angle sheets the plan view of blocks, plates, brackets and hubs was drawn as a mirror image: the front edge of the part lay next to the
front view, where the standard puts it at the bottom. The side view was right, so such a sheet contradicts itself. This was so in every set of
rounds 1 and 2 and in the first version of this round's sheets. In `set2` it concerns 43 of 120 sheets, and on all 43 the mirrored part is a
different part. Version 2 learned the mirrored rule: it gets 23 of those 43 exactly right as they were drawn, and 51 of the other 77. (This first said
40, 22 of 40 and 52 of 80. Recounted the same day in three ways: feature lists, solids, and sample points.)

- All sheets of this round were drawn again with the same seeds. The parts are the same; only first-angle sheets changed. The new fingerprints
  replace the ones above: `test4` `c385abe918d314398c9d45357228aff3d5d77a3640208766d12f060ee71ecb66`,
  `test4hub` `8e072890aa3778f58193505f71e0b43a83fee7fa86931ce1a3931e544f330b17`. The old sheets are kept as `test4_mirrored` and `test4hub_mirrored`; no model has seen them.
- `set2b` is `set2` with those 43 sheets corrected; the other 77 are bit-identical. Fingerprint `59746ca6956dce006f91000f62f1209cda2367c7f6ed6d8c8678bb259d693138`. H2 becomes: version 3 on `set2b` has at most 6 fewer exact
  parts than version 2 had on `set2` (74), so each model is tested on the kind of sheet it was taught. Version 2 on `set2b` is reported too.

## Several tries and the redraw check

`check/redraw.py` builds the answer, computes its views and tests whether every line lies on the drawing. It knows no answers. It was tuned on the
60 drawings of round 1 (pass mark 0.75) and then measured on version 2's 120 answers on `set2`, of which 74 are right: 72 passed, 67 of them right.
Then a fault was found on true parts of `test4`: it could take a side view that is not on the sheet. With that fixed and the pass mark unchanged,
80 of the same 120 pass, 74 of them right, and 40 of the 46 wrong ones are refused. The second figure is not from untouched data.
- H5: version 3 gives 8 answers per drawing (temperature 0.7). The first one that passes is taken, else the greedy one. This gets more parts of
  `set2b` and the five trained types of `test4` exactly right than the greedy answer alone (exact McNemar test, p < 0.05).

## Where it runs (added on 24 December 2026, before any training)

If a shared A100 is free to use, round 3 runs there and not on Kaggle. The drawings, their order, the
questions, the 8 sheets a step, the learning rate and fp16 are the same. What differs:

- The time limit is 8 hours instead of 7, so that all 1,148 steps are done. The learning rate then follows the steps.
- The script times a few ways of running a step (1, 2 or 4 sheets at once, with or without computing things twice to save memory) and keeps the
  fastest. On a tiny stand-in model all ways give the trainer's result from Kaggle to within 1e-7, against a change by training of 9e-5.
- Answers are written 32 at a time instead of 4, for version 2 and version 3 alike.

The hypotheses, tests and pass marks stay as they are. Only one of the two runs, A100 or Kaggle, is made and reported.

## The run, and the check on cut-open views (added on 24 December 2026, while the training ran and before any test answer was written)

The A100 run started at 14:53 IST. It chose one sheet at a time with nothing computed twice, 11.1 s a step, up to 40 GB allowed. Round 3 is not run
on Kaggle. `report4.py` does all the scoring. It was tried on made-up answers with known results and on version 2's answers to `set2` (74 of 120, as before).

While trying it, a fault in the redraw check showed up: it refused right bushings and flanges, because their front view is often drawn cut open
and the check only knew the whole view. It now also tries the front view cut along the middle and takes the one that fits better. It was seen on three true parts
of `test4` and then studied and fixed on training sheets only. The pass mark is unchanged. For H5 the mirrored plan view is not accepted, since all
sheets of this round are right.

Measured after the change and before any test answer: on 48 other training sheets of the six types, 47 right parts passed, and 13 of 48 parts with one size
changed by 8 to 30% passed too. On version 2's answers to `set2` all 74 right ones still pass, and 39 of the 46 wrong ones are refused (40 before).
The check looks only for lines that should not be there, so a part with a feature left out can pass.
