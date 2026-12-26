# The engine test

Dubframe 1.0 is planned to bring its own model engine: llama.cpp's Vulkan build, which runs on
NVIDIA, AMD and Intel cards and on the processor, in one 38 MB download. This test decides whether
its names are good enough. It compares that build with llama.cpp's CUDA build on the same photos,
model and card. The rule was fixed before anything was measured.

There are reports of Vulkan describing some pictures worse than CUDA with this family of models, such
as [llama.cpp issue 20081](https://github.com/ggml-org/llama.cpp/issues/20081). That is why it is
tested first.

## What decides

On every card that is tested, all three have to hold for Vulkan:

1. It has no more faulty names than CUDA. A name is faulty when it breaks a rule of the prompt,
   repeats an earlier one, or is missing.
2. No name is plainly wrong where CUDA's isn't. You mark those without knowing whose they are.
3. It takes at most 25% longer for each photo.

If one doesn't hold, Vulkan fails on that card, however close it was. The report also says how often
an engine gives the same name twice. That helps to explain an outcome, but it doesn't change it.

## What it does with your photos

Everything stays on your computer. The photos are only read, their contents are checked before and
after every measurement, and nothing is written in their folder. The results go to the folder you
give with `--results`, not to this repository, because names say a lot about photos.

## What makes it fair

- Both builds have to be the same release, with the same model files, context and number of photos at
  a time. The tool compares them, contents included, and refuses anything else.
- It starts each engine itself on a free port, on the one card you name, and reads in the engine's
  own log that the model and its vision part were on that card. llama.cpp goes on with the processor
  when it can't use a card, and would only seem slow.
- Eight photos are named beforehand without counting, because Vulkan prepares its programs for the
  card the first time.

## 1. Measure

Get the Vulkan and the CUDA 12.4 build of one llama.cpp release, and unpack each into a folder of
its own. NVIDIA's `cudart` files go in the CUDA folder. Close other programs that use the card.
Then, for each card:

```bash
uv run --no-sync python tools/compare_engines.py run cuda --card "RTX 3090" --llama-server CUDA/llama-server.exe --model MODEL.gguf --mmproj MMPROJ.gguf --photos PHOTOS --results RESULTS
uv run --no-sync python tools/compare_engines.py run vulkan --card "RTX 3090" --llama-server VULKAN/llama-server.exe --model MODEL.gguf --mmproj MMPROJ.gguf --photos PHOTOS --results RESULTS
```

- Add `--repeat` to measure either once more, to see how much its names change by themselves.
- For a card with 8 GB, use a smaller model with `--context 8192 --at-once 2`.
- `run vulkan --card none --limit 3` checks that the same build also works without a card. It takes
  no part in the rule.

A measurement that stops early, or isn't on the card it should be, saves nothing but the engine's log.

## 2. Mark the wrong names

```bash
uv run --no-sync python tools/compare_engines.py judge --results RESULTS
```

This opens a page that only this computer can reach. It shows each photo that the two builds named
differently, with both names, without saying which is which. Press 1 or 2 when a name is plainly
wrong, then choose a side or call it a tie. Only the marks count here. Every answer is saved at once.

## 3. Read the outcome

```bash
uv run --no-sync python tools/compare_engines.py report --results RESULTS
```

The report holds no photo's name, no caption and no folder, so it can be saved in this repository.
