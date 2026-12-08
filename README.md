# Neural Networks: Zero to Hero — my lecture code and exercises

This repo is my code from working through Andrej Karpathy's course
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
(lectures 1–7). I typed the code along with the lectures, added my own comments
on what each step does, and attempted some of the exercises he sets at the end
of the videos. The structure and most of the code follow the lectures; all
credit for the material goes to Andrej Karpathy
([course repo](https://github.com/karpathy/nn-zero-to-hero)).

## Contents

| File | Lecture | Topic |
| --- | --- | --- |
| `01_intro_to_micrograd.py` | 1 | micrograd: a scalar autograd engine (`Value`) and a small MLP trained with it |
| `02_intro_to_makemore.py` | 2 | makemore: bigram character model, first by counting and then as a one-layer neural net |
| `02-01_excersises.py` | 2 | exercises for lecture 2 (see below) |
| `03_intro_to_makemore2.py` | 3 | makemore part 2: MLP language model, learning-rate search, train/dev/test splits |
| `04_intro_to_makemore3.py` | 4 | makemore part 3: initialization, activation/gradient statistics, BatchNorm |
| `05_intro_to_makemore.py` | 5 | makemore part 4: backpropagation written out by hand |
| `06_intro_to_makemore.py` | 6 | makemore part 5: a WaveNet-style hierarchical model |
| `07_building_GPT.py` | 7 | one-line pointer to `mini_GPT/` |
| `mini_GPT/gpt_dev.py` | 7 | step-by-step build: bigram model → self-attention → multi-head attention → transformer blocks |
| `mini_GPT/gpt_implementation.py` | 7 | the final character-level GPT as a single script |
| `names.txt` | 2–6 | names dataset used in the makemore lectures |
| `mini_GPT/input.txt` | 7 | tiny Shakespeare text used in the GPT lecture |

## Exercises

What I attempted, as it stands in the code:

- **Lecture 2** (`02-01_excersises.py`)
  - E01: trigram model as a neural net (two characters in, one out), with sampling.
  - E02: 80/10/10 train/dev/test split and evaluation of the trigram model.
  - E03: sweep of the regularization strength, choosing it on the dev set and
    checking the test set once.
  - E04 and E05 (indexing instead of one-hot, `F.cross_entropy`): answered in
    comments only, not rewritten in code.
- **Lecture 3** (end of `03_intro_to_makemore2.py`)
  - E01 (beat the 2.2 validation loss): a larger configuration is trained in the
    file and the exercise is marked done, but the loss I got is not recorded.
  - E02 (initialization): answered in comments: the loss for uniform
    predictions and how to scale the weights.
  - E03 (ideas from Bengio et al. 2003): not attempted.
- **Lecture 4**: E01 and E02 are copied into the file but not solved yet.
- **Lecture 5** (`05_intro_to_makemore.py`): all four backprop exercises.
  These are the manual gradients for every step, checked against PyTorch
  autograd, the cross-entropy and BatchNorm backward passes in closed form, and
  training the MLP with my own backward pass.

## Running the code

The `.py` files are converted notebooks split into `# %%` cells, so they are
easiest to run cell by cell (VS Code, Spyder or Jupyter). Some cells train for
up to 200k steps.

Dependencies, taken from the imports:

```bash
pip install torch matplotlib numpy graphviz
```

`graphviz` is only used in lecture 1 to draw the computation graph and also
needs the Graphviz system package. The makemore files read `names.txt` from the
repo root, and the GPT files read `input.txt` from inside `mini_GPT/`, so run
each from its own folder. `gpt_implementation.py` trains a much larger model
than the rest (6 layers, 384-dim embeddings, 256-character context).

## Status

In progress:

- Lectures 8 (GPT tokenizer) and 9 (reproducing GPT-2) are not covered.
- The exercises listed above as not attempted or not solved are still open.