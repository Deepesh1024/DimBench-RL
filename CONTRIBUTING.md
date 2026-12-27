# Contributing to DimBench

DimBench is an open-source project started and maintained by [Deepesh Kumar Jha](https://github.com/Deepesh1024). You can help
with code, with drawings, or by telling me what the benchmark gets wrong. The second score exists because a reader did that.

**Have a bigger idea?** Write it up in an issue: what is wrong now, what you would change, and an example if you have one. You
don't need code for that. I'll answer point by point, and we can plan the work from there.

**Want something ready to start on?** Pick a task below.

## How it works

1. **Say what you want to do** in the task's issue, or in a new one. For anything bigger than a small fix, wait for my answer
   before you write code.
2. **Fork the repository** and send a pull request. One task per pull request.
3. **I review it**, ask questions or suggest changes, and merge it when it's ready. If something doesn't fit, I'll say why.
4. **You keep the credit.** Your commit is merged under your own name and GitHub account, and you are listed below.

## Rules

- **Scores that are already published stay as they are.** A new way of scoring is added next to `scoring.py`, not inside it.
- **Test drawings and their answer keys stay as they are.** If you find a mistake in one, open an issue.
- **Send the raw answers with every result**, so that anyone can check the score against what the model wrote.
- **Never add a drawing you may not share.** No customer or company drawings. Real drawings need an open licence and a link to
  the source.
- Code is accepted under the repository's [MIT licence](LICENSE).

## Open tasks

| | task | you need | size |
|---|---|---|---|
| 1 | Add the second score to lmms-eval | Python | medium |
| 2 | Run a model that is not on the leaderboard yet | a GPU | small |
| 3 | Sort the mistakes on real drawings by cause | no GPU, patience | small |
| 4 | Find real drawings with an open licence | no code | small |
| 5 | Add a part type to drawing-to-CAD | Python and CadQuery | large |

### 1. Add the second score to lmms-eval

[`filled_score.py`](filled_score.py) gives nothing for blank fields. The benchmark's task in
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/dimbench_rfq) reports only the first score.
Add the second one there as an extra metric and leave `score` and `exact` alone.

**Done when** it gives the same numbers as `filled_score.py` on the saved answers in `results_rfq2/`. Show it here first. Then
you open the pull request at lmms-eval yourself, so your name is on it there too. The lmms-eval maintainers decide whether to
merge it.

### 2. Run a model that is not on the leaderboard yet

Run any vision-language model on `dimbench_rfq` with lmms-eval (the command is in the [README](README.md#running-it)).

**Done when** an issue has the model's name and version, the exact command, both scores (`test` and `hard`) and the file with
all answers. It goes on the [leaderboard](https://dimbench-rl.vercel.app/#leaderboard) with a link to your run.

### 3. Sort the mistakes on real drawings by cause

On the second set of real drawings (34 sheets, 113 questions) the best model scores 63.9%. Every answer is saved in
`results_oshw2/`, and the links to the drawings are in `real/oshw2/labels.json`. Go through the wrong answers and say why each
one is wrong: a digit misread, a value left out, a value invented, a plain size listed as a callout, or something else.

**Done when** there is a table with one row per mistake and a short summary of the most common causes.

### 4. Find real drawings with an open licence

The generated drawings are cleaner than real ones. More real machining drawings are needed for testing, from open-hardware
projects that are not in the benchmark yet.

**Done when** an issue lists the links, the licence of each project and what kind of part each drawing shows. Please don't run a
model on them first.

### 5. Add a part type to drawing-to-CAD

[Version 3](drawing_to_cad/version3/README.md) knows eight part types. On a type it never saw, it gets none of 40 right. Add the
generator for a new type: the CAD part, its drawing and the program that builds it.

**Done when** the correct program scores 100% on 40 new sheets and every size needed to build the part is printed on its sheet.

## Thanks

- **Son Dao VT, RMIT University** ([SonDaoRM](https://github.com/SonDaoRM)) pointed out that blank fields earn credit in the
  first score, which led to the second one.
