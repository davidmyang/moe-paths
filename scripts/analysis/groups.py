"""Group Python annotations by shared function and argument names."""
import random
import re


def type_group_keys(prompt: str) -> list[str]:
    """The annotated argument name and the function it belongs to."""
    arg = re.search(r"(\w+)\s*:\s*$", prompt)
    keys = [f"arg:{arg.group(1) if arg else prompt.splitlines()[-1].strip()}"]
    keys += [f"def:{name}" for name in re.findall(r"def (\w+)", prompt)[-1:]]
    return keys


def split_halves(prompts: list[str], keys_fn, seed: int) -> tuple[list[set[str]], int]:
    """Two disjoint prompt sets. Prompts sharing any key are kept on one side."""
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for prompt in prompts:
        keys = keys_fn(prompt)
        for key in keys[1:]:
            parent[find(key)] = find(keys[0])
    groups: dict[str, list[str]] = {}
    for prompt in prompts:
        groups.setdefault(find(keys_fn(prompt)[0]), []).append(prompt)
    order = [groups[root] for root in sorted(groups)]
    random.Random(seed).shuffle(order)
    halves: list[set[str]] = [set(), set()]
    for group in order:
        halves[0 if len(halves[0]) <= len(halves[1]) else 1].update(group)
    return halves, len(groups)
