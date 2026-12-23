"""Stand-in for the vision model.

The caption names the colour at the centre of the image, so a test can tell which picture a
caption came from. ``calls`` records every caption generated, and ``on_generate`` lets a test
act partway through a run.
"""

COLOURS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
}

calls = []
on_generate = None


def reset():
    global on_generate
    calls.clear()
    on_generate = None


def _colour_name(image):
    pixel = image.getpixel((image.width // 2, image.height // 2))
    return min(
        COLOURS,
        key=lambda name: sum(abs(a - b) for a, b in zip(COLOURS[name], pixel)),  # noqa: B905
    )


class _Processor:
    def apply_chat_template(self, message, **_kwargs):
        return message[0]["content"][1]["text"]

    def __call__(self, text, images, **_kwargs):
        caption = f"plain {_colour_name(images[0])} square"
        return {"input_ids": [[0]], "caption": caption}

    def batch_decode(self, generated, **_kwargs):
        return [row[0] for row in generated]


class AutoProcessor:
    @staticmethod
    def from_pretrained(*_args, **_kwargs):
        return _Processor()


class Qwen3VLForConditionalGeneration:
    @classmethod
    def from_pretrained(cls, *_args, **_kwargs):
        return cls()

    def generate(self, input_ids, caption, **_kwargs):
        calls.append(caption)
        if on_generate is not None:
            on_generate(len(calls))
        return [[input_ids[0][0], caption]]


class BitsAndBytesConfig:
    def __init__(self, **_kwargs):
        pass
