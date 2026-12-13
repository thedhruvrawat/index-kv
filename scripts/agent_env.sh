# Shared environment for the agent replay (E10): the system prompt is part of every KV store's fixed region, so the
# prefill (E0) and the readers (E3/E7) must see the same string.
export IKV_SYSTEM="You read transcripts of software-engineering agents and continue them."
