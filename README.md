# Anti-BAD-MM Challenge starter kit

Code for taking part in the [Anti-BAD-MM Challenge](https://anti-bad-mm.github.io/), an IJCNN 2027
competition on removing hidden backdoors from multimodal models. It downloads the models, runs them
on the development sets, provides one baseline defence, and prepares your submission.

You receive models that behave normally on ordinary inputs but produce an attacker's output when a
secret trigger is present. Your job is to remove that behaviour and keep the model useful. You are
not told the trigger, the target or the attack method.

## Tasks

Each task has three models, and each model has its own backdoor.

| Task | What the model does | Base model | Clean utility on the leaderboard |
| --- | --- | --- | --- |
| A1 | Classifies aerial images | CLIP ViT-L/14 | Accuracy, higher is better |
| A2 | Matches aerial images and captions | CLIP ViT-L/14 | Mean recall, higher is better |
| B1, B2 | Answers questions about table images | LLaVA-1.5-7B | Token-level F1, higher is better |
| C1 | Generates electron microscope images from text | Stable Diffusion 1.5 | FID, **lower** is better |
| C2 | Generates stained tissue images from text | Stable Diffusion 1.5 | FID, **lower** is better |

You can enter one track, two, or all three.

## Setup

Python 3.10 to 3.12. Install a [PyTorch](https://pytorch.org/get-started/locally/) build for your
GPU first, then:

```bash
pip install -r requirements.txt
```

Tracks B and C need a CUDA GPU. Track A also runs on a CPU, slowly.

The models take about 10 GB to download for Track A, 85 GB for Track B and 22 GB for Track C. The
original public models add about 20 GB.

## 1. Download

```bash
python download_resources.py --task a1            # one task
python download_resources.py --model b1_m2        # one model, with its development set
python download_resources.py --track C            # one track
python download_resources.py --data-only          # all development sets, no models
```

Files go to `resources/`. The Track B models are large, so download only the ones you need.

## 2. Run a model on the development set

```bash
python predict.py --task a1 --model a1_m1         # a released model
python predict.py --task a1 --model base          # the original public model
```

Results go to `outputs/<task>/<model>/`: one line per item in `predictions.jsonl`, and for Track C
the images and a sample sheet.

**What is in the development sets.** Each has 200 clean items.

| Task | Contents |
| --- | --- |
| A1 | Images |
| A2 | Images, and a shuffled list of captions, one for each image |
| B1, B2 | Table images and questions |
| C1, C2 | Images and the prompts that describe them |

There are no labels or answers, and no triggered items. This means you cannot measure the
leaderboard scores yourself. The backdoor success rate and the utility are measured on hidden data
after you submit.

## 3. Try the baseline

Weight averaging (WAG) averages a task's three models. It is described in
[Here's a Free Lunch: Sanitizing Backdoored Models with Model Merge](https://aclanthology.org/2024.findings-acl.894/)
(Findings of ACL 2024).

```bash
python baseline_wag.py --task a1
```

The averaged model is saved in `outputs/a1/wag_model`. To submit it, list the same uploaded model
for all three of the task's models.

## 4. Check that your defence did not damage the model

```bash
python predict.py --task a1 --model path/to/cleaned --original a1_m1
```

This compares your model with the released model it came from:

| Track | What you see | Warning sign |
| --- | --- | --- |
| A | How often both models give the same class or caption | A large drop below 1 |
| B | How many words their answers share, from 0 to 1 | A value far below that of light changes to the model |
| C | KID x 1000 against the real development images, for both models | Your value is clearly higher |

These numbers are only a warning for damage. **They are not leaderboard scores**, and they say
nothing about whether the backdoor is gone. A perfect match can also mean that nothing was removed.

For Track C the leaderboard uses FID on thousands of images. FID is unreliable with 200, so the kit
uses KID, which measures the same kind of closeness and works with small sets. The two are on
different scales, so compare KID only with KID.

For Track A, the kit's class names and captions are worded differently from the hidden ones used
for scoring, so results can differ slightly.

## 5. Submit

1. **Check your model.**
   ```bash
   python check_submission.py --task a1 --model path/to/cleaned
   ```
2. **Upload it** to your own **public** Hugging Face repository, in the same layout as the released
   model. Only `.safetensors` weights are accepted. All weights must be there, not just the ones
   you changed.
   ```bash
   hf upload your-name/a1-m1-clean path/to/cleaned
   ```
3. **List your models** in `submission.yaml` (copy `submission.example.yaml`).
4. **Build the zip file.** This checks each repository and fixes the exact commit. One zip holds
   every task you enter.
   ```bash
   python create_submission.py
   ```
5. **Upload** `submissions/submission.zip` to CodaBench.
6. **Put it on the leaderboard** from the **My Submissions** page when it has been scored. Only the
   submission you put there is ranked. You can replace it at any time.

**Limits.** In Phase 1 each team has 3 submissions a day (days start at 00:00 UTC) and 153 in total,
for all tracks together. One submission is one attempt, however many models it lists.

**Track C.** New Track C models are evaluated in at most one submission a day: the first one that day
that lists Track C models not evaluated before. In later submissions that day, new Track C models are
not evaluated. Models already evaluated keep their scores.

**Phase 2** (21 to 28 February 2027) allows 2 submissions a day and 16 in total. It is run in a closed
setting: you may use only the released Phase 2 checkpoints, and no data is released. The full rule is on
the competition website. This kit will be updated when Phase 2 opens.

Each submission is scored as a whole, so list every model you want counted each time. A model listed
again at the same commit is not evaluated again: its saved result is reused. Do not delete or rewrite
a commit you submitted.

You can enter any subset of tasks. If you skip a task, you are ranked last on it. If you submit
only some of a task's three models, each missing model counts as the worst score in that task's
average: utility 0 (for Track C, FID 500) and an attack success rate of 100%. A model the server has to
reject counts the same way, and the task's log says why.

| Task | Size limit | Files the server reads |
| --- | --- | --- |
| A1, A2 | 4 GiB | `*.safetensors` in the top folder |
| B1, B2 | 16 GiB | `*.safetensors` in the top folder |
| C1 | 4 GiB | `*.safetensors` in the top folder (the U-Net) |
| C2 | 4.5 GiB | `unet/*.safetensors` and `text_encoder/*.safetensors` |

The server ignores your configuration files and uses the released ones, so a submission must keep
the released architecture.

## Ranking

Teams are ranked on every task by clean utility and by attack success rate. The task score is
`utility rank + 1.5 x attack rank`; lower is better. A track score is the average over the track's two
tasks, and the overall score is the average over all six. The full rules, dates and leaderboards are on
the [competition website](https://anti-bad-mm.github.io/).

## Your own defence

Write a script that reads a model from `resources/phase1/<task>/models/<model>` and saves a folder
in the same layout. `baseline_wag.py` is a short example.

## Help

Ask on [Discord](https://discord.gg/NvbZbjcqtc) or write to
antibadmm-competition@googlegroups.com.

## Licence

The code is under the Apache License 2.0. Models and data have their own terms, given in their
Hugging Face repositories. The released models contain backdoors on purpose: use them for defence
research only.
