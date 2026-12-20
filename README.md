# Athanor

Athanor is a solver for ARC-AGI-2, a set of puzzles that each hide a rule. An ARC-AGI-2 task shows a few pairs of grids made by one hidden rule, then asks for the output of a new input.

A solver that writes programs can run each one on the examples and drop those that fail. That says nothing about a program that passes for the wrong reason: a rule can fit every example and still be wrong. Athanor adds a second check for exactly this case. A second model, the reviewer, reviews each answer without seeing the solver's chain of thought.

**Result: 95.7% on the ARC-AGI-2 public evaluation set at $3.39 per task.** That is 113.83 points on 119 of the 120 tasks, self-reported, with the best run kept for each task. One task is left out for a known data problem (see [RESULTS.md](RESULTS.md)). The cost is the average per task, counting every model call in the traces. It is the lowest cost per task among the listed systems above 95%.

![ARC-AGI-2 public eval: cost vs. accuracy](docs/images/cost_vs_accuracy.png)

| System | Score | Cost / Task | Method |
|---|---:|---:|---|
| [Confluence](https://github.com/confluence-labs/arc-agi-2) | 97.9% | $11.77 | Program synthesis + vote |
| [Squeeze-Evolve](https://arxiv.org/abs/2604.07725) | 97.5% | $5.93 | Evolutionary recombination |
| **Athanor (this work)** | **95.7%** | **$3.39** | **Code-verified hypothesis refinement + independent reviewer** |
| [Darwinian Evolver (Imbue)](https://github.com/imbue-ai/darwinian_evolver) | 95.1% | $8.71 | Evolutionary search over programs |

Each score and cost is reported by its own authors, and run selection is not documented for the others, so this is not a strict ranking. Two of the systems scored higher than Athanor. See [RESULTS.md](RESULTS.md) for per-task scores, the cost breakdown, and the hard-pair frontier analysis.

## One real run

Here is a real run where the reviewer mattered: task `eee78d87` of the public evaluation set. The full trace is [release_runs/eee78d87.json](release_runs/eee78d87.json).

![Task eee78d87: three examples and the test input](docs/images/eee78d87_task.png)

**1. Three examples and a question.** Each input is a 6 by 6 grid with one small shape on orange. Each output is 16 by 16: the shape repeats across it in black, and in maroon near the middle. The shapes are a plus, an H and an X. The test shape is four corners, and its center is empty. That cell decides this run. In the code below, 0 is black, 7 is orange and 9 is maroon.

**2. A rule that passes.** The solver tried ideas in Python until its sixth experiment matched all three examples. The rule looks at three cells of the shape (a corner, the top edge and the left edge) and builds a 3 by 3 tile from them. It never reads the center. It simply assumes that the center is always filled:

```python
tile = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
# (0,0) always 0
```

Before submitting, the solver noticed that the test would get the same output as example 3, a different shape, and wrote: "Wait, that doesn't feel right for an ARC puzzle." It submitted the rule anyway, and the program passed all three examples.

**3. The reviewer says no.** The reviewer got the puzzle, the written rule, the program and its answer for the test. It was not shown the solver's reasoning, so it did not know about the doubt. It worked out its own rule, then compared:

> "Because the shapes in Training Examples 0, 1, and 2 (a +, an H, and an X) all happen to have a colored pixel at their center (shape[1][1]), your hardcoded assumption that tile[0][0] is always 0 happened to work."
>
> "But look at Test Example 0. The shape is four Red corners. The center of this 3x3 shape is Orange (7)!"
>
> "The submission overfits to a coincidence in the training set [...]"
>
> VERDICT: REJECT

**4. Start again from notes.** After a rejection, the solver does not carry on in the same conversation. It writes notes, called a checkpoint, and a fresh conversation starts from the puzzle, the review and those notes. The new rule drops the three special cells and repeats the shape itself:

```python
val = int(shape[(r - 5) % 3][(c - 5) % 3])
```

The reviewer had included a program with this fix, and the solver used it almost unchanged.

**5. Accepted, and correct.** The reviewer approved the second answer: "The overfitted hallucination of a colored center pixel from the previous attempt is gone." Only then was the answer compared with the hidden output, which neither model was given. It matched.

![The first answer and the second answer for the test input](docs/images/eee78d87_answers.png)

An ARC answer counts only if every cell is right. The first answer was wrong in 36 cells of 256, each the center of a repeated shape. Both programs passed all three examples, so the examples alone could never tell the two rules apart.

The run was saved on March 28, 2026. The solver is Claude Opus 4.6 and the reviewer is Gemini 3.1 Pro Preview. The run cost $3.27. Code and quotes are shortened excerpts from the released trace, where [...] marks a cut. The trace counts examples from 0, so its Training Example 0 is Example 1 in the image.

## How it works

There are three parts: a solver, a reviewer, and plain code that passes work between them.

- **Solver.** Claude Opus 4.6. It studies the puzzle, runs experiments, writes the rule in plain language, then submits a `solve()` program.
- **Reviewer.** Gemini 3.1 Pro Preview, called when a program passes every example. It answers APPROVE, REJECT, or EXPAND_CANDIDATES, which asks for a second candidate when two readings of the rule are both plausible. ARC-AGI-2 allows two attempts per test output. The code and the other documents call the reviewer the reflector.
- **Orchestrator.** Plain code between the two. It runs the programs, passes results across, and restarts the solver's context after a rejection or when it reaches 170,000 tokens.

Three ideas decide how they work together.

### 1. Check with code, not with words

Many questions about a grid have a yes or no answer. Answering them in words means going through the cells one by one, where it is easy to slip. A few lines of code settle them for far fewer tokens.

A real example from the trace of task `6ffbe589`. The question: do the 12 magenta cells land on themselves when this 13 by 13 pattern is turned?

```python
# Check all rotations for color 6
pattern = np.array(train_samples[0]['input'])[0:13, 6:19]
mask_in = (pattern == 6)

for k in range(4):
    print(f"k={k} ({k*90}° CCW) matches?", np.array_equal(np.rot90(mask_in, k), mask_in))
```

```
k=0 (0° CCW) matches? True
k=1 (90° CCW) matches? False
k=2 (180° CCW) matches? True
k=3 (270° CCW) matches? False
```

The code is about 57 tokens and its printed answer about 39 more. In words, the same check means comparing 169 cells four times, with a chance to slip on every one.

The solver can run as many of these experiments as it likes. Only submitted programs count toward its limit on tries.

It has two ways to run code:

- **A persistent session** (`run_code_in_previous_runtime`) works like a notebook: imports, parsed grids and helper functions stay loaded, so the next check is only the check itself. The code above ran there, which is why it never imports anything or loads the puzzle.
- **A one-off run** (`run_code`) starts clean, for when the solver wants a result that does not depend on anything built up earlier.

The solver chooses on each call. Across the 119 traces it ran 2,740 experiments: 88.5% in the persistent session and 11.5% one-off.

### 2. Hide the chain of thought from the reviewer

On the way to an answer, the solver produces a chain of thought (CoT): its step-by-step reasoning. A reviewer that is shown it can be pulled into continuing that reasoning instead of judging the result. It is then no longer independent, and that costs the most when the solver has reasoned its way to a wrong rule. So Athanor's reviewer gets the rule and the program, but never the CoT behind them. It has to work out the puzzle for itself first, and then compare.

| The reviewer is given | The reviewer is not given |
|---|---|
| The puzzle, on its first turn | The solver's chain of thought: its reasoning tokens, or any summary of them |
| The written rule | The solver's experiments and their output |
| The `solve()` program | The solver's dead ends |
| The program's answers for the test inputs | |
| The program's result on the examples | |

The reviewer also comes from a different model family than the solver, because models from one family are more likely to share a blind spot.

### 3. Pass on notes, not transcripts

A long search would fill the solver's context. Athanor doesn't wait for that. At 170,000 tokens, well inside the model's 1 million, the solver writes down what it knows, and a fresh context takes over. The fresh context starts from the notes and the puzzle.

The notes have a fixed outline: the current rule, facts that were verified, results of experiments, the last program, and what failed and why.

The same thing happens after a rejection, when the old conversation is built around an answer that did not hold up. The reviewer's critique then goes into the notes too.

The code and [docs/design.md](docs/design.md) call this mechanism Inter-Context Artifact Exchange (ICAE). See that document for the full design rationale and competitive context.

## What the reviewer caught and missed

The reviewer is there mainly to stop a program that passes every example and is still wrong. When it sent one back, the solver nearly always recovered. But it also approved some wrong answers.

- **11 of 12 runs with a rejection ended fully solved.** The one that did not is task `faa9f03d`. In some of the 12 the rule itself was right, and the reviewer caught a fault in the program.
- Separately, it asked for a second candidate in 11 runs, one of them also among the 12, because more than one reading of the rule was plausible.
- **Four tasks scored zero, and on all four the reviewer had approved the final answer.**

These counts come from the released traces. Three of the 119 (`28a6681f`, `6e4f6532` and `e12f9a14`) hold no reviewer verdict. In those the solver only checked its own answer. All three were solved.

The traces are the best run per task, so they cannot tell you how often the reviewer is right. There is also no ablation: the reviewer, the checkpoints and the code session were not switched off one at a time, so there is no measure of how much each adds.

**95.7% is the best run per task, not one pass over the set.** The best run recorded for each task during development was kept, usually out of one to three. A fresh single run should be expected to score below 95.7%.

## What came next

Athanor led to [CCARC](https://github.com/dastin359/CCARC), where the agent loop is given to Claude Code instead of a custom orchestrator. Checking with code and writing things down both moved with it, each in a different form. The second model did not.

| | Athanor | CCARC |
|---|---|---|
| Agent loop | A custom orchestrator | Claude Code as it ships |
| Running code | Two Python tools: a persistent session and a one-off run | Neither tool. Claude Code already has a mature shell tool, and the agent gets the effect of a persistent session by keeping its earlier code in a script and running it again |
| Memory | Notes that replace the conversation, written at 170,000 tokens or after a rejection | Files that sit outside the conversation. The rule has to be written in one before a program is accepted |
| Review | A second model that never sees the solver's reasoning | No second model. The solver audits its own answer, and a simple check flags test answers that break a pattern every example follows |
| Model | Claude Opus 4.6 | Claude Opus 5, high effort |
| Score | 95.7% on 119 public tasks | 96.81% on all 120 public tasks |

Both scores are self-reported. The two systems ran on different models, so the scores do not compare the two designs.

## Quickstart

1. Install dependencies.
```bash
cd /path/to/athanor
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
# For Phoenix observability (optional):
# pip install -e ".[phoenix]"
```

2. Point to the external ARC dataset root (no task JSONs are bundled).
```bash
export ARC_DATA_ROOT=/path/to/ARC-AGI-2
```

3. Set model credentials.
```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...       # for OpenAI Responses API models
export GOOGLE_API_KEY=...       # for the Gemini independent reflector
```

4. Launch the web demo (batch dashboard).
```bash
python -m athanor web
# Or pre-spawn instances for specific tasks and auto-start:
# python -m athanor web --tasks 269e22fb a32d8b75 --auto-start
```

5. Open the dashboard URL it prints (default `http://127.0.0.1:7860`). The dashboard hosts one or more solver instances:
   - Click **+** to add a new puzzle instance (leave the task ID blank for a generic instance where you pick the puzzle inside the UI).
   - Inside an instance, pick a task ID and click **Solve**, or load any of the 119 release checkpoints from the dropdown to inspect a finished run.

## Reproducibility

- The web UI's production defaults (`max_turns=200`, `max_test_predictions=2`, `thinking_effort=medium`, `reflection_thinking_effort=max`, `compression_thinking_effort=max`, `compression_threshold=170000`) are the typical settings used to produce the release result. Individual runs across the 119-checkpoint set vary slightly.
- The $3.39 per-task average counts every model call that appears in the traces of the 119 release runs ($403.87 in total). In eight runs the saved usage record (`state.usage`) leaves out some model calls that are in the trace history; those calls are priced from the token counts in the trace, at the same rates the records use. Some of them carry no token count, so $3.39 is a lower bound. `tools/cost_from_traces.py` recomputes the figure from `release_runs/`. The technical report in `paper/` gives $3.12: it was computed from the usage records alone and assumes the 119 tasks run as one batch that shares the cached system prompt.
- Each release checkpoint in `release_runs/` embeds its own exact config in `state.config`. Loading one restores the precise settings for that run.
- Model-side nondeterminism may remain depending on provider/runtime.

## Safety

Model-generated Python execution is **unsafe** and intended only for isolated local research environments.

- The web UI enables code execution by default (`unsafe_local_exec = true` in the web config). Model-generated code runs in the local Python process.
- Use a container or VM with minimal privileges and no sensitive files.

See the [Threat Model section of docs/design.md](docs/design.md#threat-model).

## Documentation

- [RESULTS.md](RESULTS.md) — full-eval score, cost analysis, hard-pair frontier
- [docs/design.md](docs/design.md) — design rationale, architecture, competitive context, terminology, threat model
- [docs/zero_solve_subset.md](docs/zero_solve_subset.md) — frozen 2026-04-12 snapshot methodology and reproduction queries

## License

MIT. See [LICENSE](LICENSE).
