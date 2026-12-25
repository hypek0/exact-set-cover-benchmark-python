# Solve set cover using forced-set reductions, greedy bounds, and branch-and-bound.
import os
from pathlib import Path


def solve_case(universe, subsets):
    full = (1 << universe) - 1
    masks = list({mask & full for mask in subsets if mask & full})
    selected = 0

    while True:
        keep = []
        for i, mask in enumerate(masks):
            if not any(i != j and mask | other == other
                       for j, other in enumerate(masks)):
                keep.append(mask)
        masks = keep
        union = 0
        for mask in masks:
            union |= mask
        if union & full != full:
            return -1

        owners = [-1] * universe
        counts = [0] * universe
        for i, mask in enumerate(masks):
            bits = mask & full
            while bits:
                bit = bits & -bits
                e = bit.bit_length() - 1
                counts[e] += 1
                owners[e] = i
                bits ^= bit
        forced = {owners[e] for e in range(universe)
                  if ((full >> e) & 1) and counts[e] == 1}
        if not forced:
            break
        forced_union = 0
        for i in forced:
            forced_union |= masks[i]
        selected += len(forced)
        full &= ~forced_union
        if not full:
            return selected
        masks = list({mask & full for i, mask in enumerate(masks)
                      if i not in forced and mask & full})

    if not full:
        return selected

    choices = [[] for _ in range(universe)]
    for mask in masks:
        bits = mask & full
        while bits:
            bit = bits & -bits
            choices[bit.bit_length() - 1].append(mask)
            bits ^= bit
    choices = tuple(tuple(row) for row in choices)
    blocked = [0] * universe
    for e, row in enumerate(choices):
        for mask in row:
            blocked[e] |= mask
    blocked = tuple(blocked)

    uncovered = full
    greedy = 0
    while uncovered:
        best_mask = 0
        best_gain = 0
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain, best_mask = gain, mask
        if not best_gain:
            return -1
        uncovered &= ~best_mask
        greedy += 1
    best = selected + greedy
    seen = {}
    all_masks = tuple(masks)

    def search(uncovered, depth):
        nonlocal best
        if not uncovered:
            if depth < best:
                best = depth
            return
        if depth >= best:
            return
        previous = seen.get(uncovered)
        if previous is not None and previous <= depth:
            return
        seen[uncovered] = depth

        maxgain = 0
        for mask in all_masks:
            gain = (mask & uncovered).bit_count()
            if gain > maxgain:
                maxgain = gain
        if not maxgain:
            return
        lower = (uncovered.bit_count() + maxgain - 1) // maxgain
        if depth + lower >= best:
            return

        remaining = uncovered
        packed = 0
        blocked_bits = 0
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            if not blocked_bits & bit:
                packed += 1
                blocked_bits |= blocked[bit.bit_length() - 1]
        if depth + packed >= best:
            return

        bits = uncovered
        chosen = -1
        fewest = len(all_masks) + 1
        while bits:
            bit = bits & -bits
            bits ^= bit
            e = bit.bit_length() - 1
            n = len(choices[e])
            if n < fewest:
                chosen, fewest = e, n
                if n == 1:
                    break
        pending = list(choices[chosen])
        while pending:
            index = 0
            gain = (pending[0] & uncovered).bit_count()
            for i in range(1, len(pending)):
                candidate_gain = (pending[i] & uncovered).bit_count()
                if candidate_gain > gain:
                    index, gain = i, candidate_gain
            mask = pending.pop(index)
            search(uncovered & ~mask, depth + 1)

    search(full, selected)
    return best


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    source = next(path for path in input_dir.iterdir() if path.is_file())
    data = list(map(int, source.read_bytes().split()))
    pos = 0
    cases = data[pos]
    pos += 1
    results = []
    for _ in range(cases):
        universe, count = data[pos], data[pos + 1]
        pos += 2
        subsets = []
        for _ in range(count):
            size = data[pos]
            pos += 1
            mask = 0
            for element in data[pos:pos + size]:
                mask |= 1 << element
            pos += size
            subsets.append(mask)
        results.append(str(solve_case(universe, subsets)))
    output_dir.mkdir(parents=True, exist_ok=True)
    name = source.name[:-3] + ".out" if source.name.endswith(".in") else source.name + ".out"
    (output_dir / name).write_text("\n".join(results) + "\n")


if __name__ == "__main__":
    main()
