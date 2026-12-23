"""Stand-in for the Qwen image helper."""


def process_vision_info(message):
    images = [
        part["image"] for turn in message for part in turn["content"] if part["type"] == "image"
    ]
    return images, None
