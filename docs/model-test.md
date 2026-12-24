# The model test

This compares models on your own photos, to choose Dubframe's default model or one for yourself. The
rule for winning was fixed before any model was measured.

## How the default was chosen

The default is Qwen3.5-9B 8-bit. The project's owner chose it on December 24, 2026, after the
measured part of this test and without the blind part. So the numbers below are measured, but nobody
has yet compared its names with the others' without knowing whose they were.

This was with 99 photos on an RTX 3090 with 24 GB, and llama.cpp b12244 for all but the first. Faults
are names that broke a rule, repeated or were missing.

| Setup | Seconds per photo | Faults |
| --- | --- | --- |
| The old setup, Qwen3-VL-8B 4-bit in PyTorch | 1.88 | 1 |
| **Qwen3.5-9B 8-bit** | 2.03 | 2 |
| Qwen3.5-9B 4-bit | 2.04 | 2 |
| Qwen3-VL-8B 4-bit | 2.29 | 3 |
| Qwen3.8-27B 4-bit | 3.29 | 3 |
| Qwen3.5-4B 4-bit | 0.96 | 6 |
| Qwen3.5-4B 4-bit on a GTX 1070 with 8 GB | 8.63 | 8 |
| Qwen3.5-2B 4-bit without a graphics card, 20 photos | 146.67 | 0 |

By these numbers it is slightly slower than the old setup and had one more fault. A difference of one
or two faults in 99 photos says little. The 4B lost at least one good name to a fault in Dubframe,
which doesn't read words joined by hyphens.

You can use another model for any run.

## What it does with your photos

Everything stays on your computer. The photos are only read. Their contents are checked before and
after every measurement, and nothing is written in their folder. The results go to
`%LOCALAPPDATA%\Dubframe\model-test`, not to this repository, because names say a lot about photos.

## What takes part

| Entrant | Files | Where | Size |
| --- | --- | --- | --- |
| `today` | All of `Qwen/Qwen3-VL-8B-Instruct` | Run by PyTorch | 17.5 GB |
| `qwen3-vl-8b-q4` | `Qwen3VL-8B-Instruct-Q4_K_M.gguf`, `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` | `Qwen/Qwen3-VL-8B-Instruct-GGUF` | 5.8 GB |
| `qwen3.5-9b-q8` | `Qwen3.5-9B-Q8_0.gguf`, `mmproj-F16.gguf` | `unsloth/Qwen3.5-9B-GGUF` | 10.4 GB |
| `qwen3.5-9b-q4` | `Qwen3.5-9B-Q4_K_M.gguf`, and the `mmproj` above | `unsloth/Qwen3.5-9B-GGUF` | 5.7 GB |
| `qwen3.5-4b-q4` | `Qwen3.5-4B-Q4_K_M.gguf`, `mmproj-F16.gguf` | `unsloth/Qwen3.5-4B-GGUF` | 3.4 GB |
| `qwen3.8-27b-q4` | `Qwen3.8-27B-UD-Q4_K_M.gguf`, `mmproj-F16.gguf` | `unsloth/Qwen3.8-27B-GGUF` | 17.5 GB |
| `small-gpu` | The files of `qwen3.5-4b-q4`, on an 8 GB card | | |
| `cpu` | `Qwen3.5-2B-Q4_K_M.gguf`, `mmproj-F16.gguf` | `unsloth/Qwen3.5-2B-GGUF` | 1.9 GB |

The places are on Hugging Face, and the sizes are from December 2026. Give each model a folder of
its own, because several of the `mmproj` files have the same name.

`today` is the setup of the old scripts: PyTorch, 4-bit, 32 tokens. The README says what to install
for `--engine transformers`. Do that in a separate copy of the repository, so your working copy
stays small.

## 1. Pick the photos

Copy 100 photos into a folder of their own: people, places, screenshots, photos with text, dark or
blurry shots, and a few sets that look nearly the same.

## 2. Measure each model

Close other programs that use the graphics card. Then run each entrant once. This starts the
server, measures, and stops the server again:

```bash
uv run --no-sync python tools/compare_models.py run qwen3.5-9b-q8 --photos PHOTOS --start-server "llama-server -m MODEL.gguf --mmproj MMPROJ.gguf -c 16384 -np 4 -ngl 99"
```

`today` needs no server:

```bash
uv run --no-sync python tools/compare_models.py run today --photos PHOTOS
```

- Options such as `--server`, `--start-server` and `--gpu` work as they do in `dubframe`.
- llama.cpp has to be new enough to know the model. It says so at once when it isn't.
- With more than one card, set the environment variable `CUDA_VISIBLE_DEVICES` so that only the
  right one is used.
- If the 27B model runs out of memory, use `-np 2 -c 8192`.
- For `small-gpu`, let the server see only the small card, and use `-np 2 -c 8192`. For `cpu`, set
  `CUDA_VISIBLE_DEVICES` to `-1` and use `-np 1 -c 4096 -ngl 0`. Both can take `--limit 20`.

A measurement stops when another model answers than the one it is about, or when a photo changed. A
stopped measurement saves nothing.

It notes how many names broke a rule of the prompt, how many repeat, how many photos got no name,
the seconds for each photo, and the most memory each card had in use. The time leaves out loading
the model. It is for as many photos at once as the server takes, because that is how Dubframe runs.
The memory is that of the whole card, with what was in use before beside it, because Windows doesn't
say it for one program.

## 3. Judge the names

```bash
uv run --no-sync python tools/compare_models.py judge
```

This opens a page that only this computer can reach. It shows a photo and two names, one from
today's setup and one from a challenger, without saying which is which. Choose the better one, or
call it a tie, and mark any that are plain wrong. Every answer is saved at once, so you can stop and
go on later.

The two challengers with the fewest names that broke a rule, repeat or are missing take part. These
numbers can't tell whether a name fits its photo, and between equals the faster one goes first. So
`report` says when others are close behind. `--challengers` picks others, or more than two. Each one
adds a pair for every photo.

Two equal names count as a tie without being asked. A photo without a name counts as plain wrong,
and loses.

## 4. Read the outcome

```bash
uv run --no-sync python tools/compare_models.py report
```

The report compares the challengers with the old setup, which it calls today's. A challenger with more plain wrong names than today's setup is out. Otherwise it wins when it is
preferred for at least 60 of 100 photos, with ties split. When it is preferred for more than 40 but
fewer than 60, it wins only if it needs at least 25% less time for each photo. If both win, the one
that is preferred more often does.

The report holds no photo's name, no caption and no folder, so it can be saved in this repository.
