# Shared environment for the Long Code Arena completion runs: the system prompt is part of every KV store's fixed
# region, so the prefill (E0) and the readers (E3/E7) must see the same string.
export IKV_SYSTEM="You are a coding assistant. You read a code repository and complete code in it."
