from __future__ import annotations

from typing import Any, Dict, List, Sequence


def build_user_conversation(image: Any, prompt: str) -> List[Dict[str, Any]]:
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }]


def build_assistant_conversation(image: Any, prompt: str, target_text: str) -> List[Dict[str, Any]]:
    return build_user_conversation(image, prompt) + [{
        "role": "assistant",
        "content": [{"type": "text", "text": target_text}],
    }]


def processor_batch(
    processor,
    conversations: Sequence[List[Dict[str, Any]]],
    *,
    add_generation_prompt: bool,
    fallback_images: Sequence[Any],
):
    texts = [
        processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        for conversation in conversations
    ]
    # Images are already in the model frame (see frame.py), so they go straight in.
    return processor(text=texts, images=list(fallback_images), return_tensors="pt", padding=True)
