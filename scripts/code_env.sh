# Shared environment for the code (RepoQA) runs: the system prompt is part of every KV store's fixed region, so the
# prefill (E0) and the readers (E3/E4/E7) must see the same string. Source this file before running them.
export IKV_SYSTEM="You answer questions about a code repository. When asked for a function, return that function's code verbatim in a code block and nothing else. If it is not in the repository, reply exactly: not found."
