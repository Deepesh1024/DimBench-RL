# Quiet bugs

Five coding tasks for training and testing AI agents. In each one, nothing crashes and the result is wrong: a reward that is too kind, a picture
that changes between two calls, a mirrored drawing, an average that hides a shortcut, a results table that rewards crashing.

The first four come from real bugs and mistakes of mine while building [DimBench-RL](https://github.com/Deepesh1024/DimBench-RL), a benchmark for
reading engineering drawings. The fifth uses its real model answers, with invented crashes. Bugs like these are easy to miss, because the usual
signal, an error or a red test, never comes.

| task | what the agent does | where it comes from | level (my guess) |
|---|---|---|---|
| [`junk-entries`](tasks/junk-entries/instruction.md) | fix a reward function that gives full marks to replies with junk in them, everywhere it happens | my scorer, fixed in [lmms-eval #1841](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1841). The same slip was still in a second scorer when I wrote this task | medium |
| [`same-item-same-image`](tasks/same-item-same-image/instruction.md) | make a drawing generator repeatable without changing anything else | my generator, 7 December 2026 | medium |
| [`mirrored-view`](tasks/mirrored-view/instruction.md) | fix first-angle drawings whose view from above is a mirror image, and what depends on it | my CAD drawing generator, 24 December 2026, after two models had been trained on it | hard |
| [`weak-spots`](tasks/weak-spots/instruction.md) | write a tool that finds hidden weak spots in a model's results, without false alarms | my first trained model: 37 of 50 plates with three holes right, 1 of 81 with four or more | hard |
| [`honest-table`](tasks/honest-table/instruction.md) | write a whole report program from a specification, for files that crashed runs left behind | real answers of four models; the crashes are invented | hard, longest |

The tasks use the [Harbor](https://github.com/harbor-framework/harbor) format, so any agent that Harbor supports can run them.

## How a task is graded

The reward is 1 if every hidden check passes, otherwise 0. `checks.json` in the verifier's log says which checks failed.

- **The agent never meets the tests.** It works without root rights and without internet. Only the file it was asked to change goes to a second,
  fresh container with the hidden tests.
- **Submitted code is never imported by the grader.** It runs as the user `nobody` in its own process, which cannot read the tests or write the
  reward. Whatever it leaves running is stopped.
- **The right answers are worked out during grading,** by a reference that only the grader has, mostly on new data.
- **Any correct solution has to pass.** Each task has two reference solutions, written in different ways.

## Right and wrong attempts

`attempts/` has wrong fixes for every task, and cheats for three of them: the obvious one-word fix, hard-coded examples, a program that tries to
write its own reward, a link to the grader's files. `python check.py` runs all of them through Harbor.

**54 of 54 came out as they should** (25 December 2026, all results in [`attempts/results.json`](attempts/results.json)):

| | runs | reward |
|---|---|---|
| correct solutions | 11 | 1 every time |
| wrong fixes | 30 | 0 every time |
| cheats | 8 | 0 every time |
| nothing changed | 5 | 0 every time |

One of the correct solutions was meant to be a wrong fix of `mirrored-view`. It passed, and the drawing turned out to be right.

Two of my own fixes fail these tasks. The public fix of `junk-entries` covers one of two scorers, and my fix of `same-item-same-image` changed the
JPEG quality of most hard sheets. Writing these tasks is how I found out.

## Run it

```bash
pip install harbor                                 # Docker has to be running
HARBOR_TELEMETRY=off harbor run -p tasks -a oracle  # the reference solutions; Harbor sends usage statistics otherwise
harbor run -p tasks -a <agent> -m <model>          # your agent
python check.py                                    # all attempts, right and wrong
```

## Limits

- Five tasks are a small set, and all come from one person's work on evaluation and CAD code.
- The first three bugs and my fixes for them are public on GitHub. Agents have no internet here, but a model may have seen them in training. For
  the first two, the tests ask for more than the public fixes did.
- The levels are my guess. No AI model has been tried on the tasks yet, so I do not know how often one solves them.
- Checked on an ARM Mac (Linux containers on arm64). Not yet run on x86.
