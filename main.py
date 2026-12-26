# Exact set cover via SWAR packed gains, gain-profile bound, and IDA-style decision search.
import os
from pathlib import Path


def _reduce_masks(masks, full):
    ordered = sorted({mask & full for mask in masks if mask & full}, key=int.bit_count, reverse=True)
    kept = []
    for mask in ordered:
        if not any(mask & ~prior == 0 for prior in kept):
            kept.append(mask)
    return kept


def solve_case(universe, subsets):
    full = (1 << universe) - 1
    masks = _reduce_masks(subsets, full)
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    if universe == 0:
        return 0

    selected = 0
    while full:
        degree = [0] * universe
        owner = [-1] * universe
        for i, mask in enumerate(masks):
            bits = mask
            while bits:
                bit = bits & -bits
                e = bit.bit_length() - 1
                degree[e] += 1
                owner[e] = i
                bits ^= bit
        forced = {
            owner[e]
            for e in range(universe)
            if (full >> e) & 1 and degree[e] == 1
        }
        if not forced:
            break
        selected += len(forced)
        covered = 0
        for i in forced:
            covered |= masks[i]
        full &= ~covered
        if not full:
            return selected
        masks = _reduce_masks(
            (mask for i, mask in enumerate(masks) if i not in forced),
            full,
        )

    remaining = [e for e in range(universe) if (full >> e) & 1]
    blocked0 = [0] * universe
    degree = [0] * universe
    for mask in masks:
        bits = mask
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            blocked0[e] |= mask
            degree[e] += 1
            bits ^= bit
    remaining.sort(
        key=lambda e: ((blocked0[e] & full).bit_count(), degree[e])
    )
    remap = {old: new for new, old in enumerate(remaining)}
    remapped = []
    for mask in masks:
        new_mask = 0
        for old, new in remap.items():
            if mask & (1 << old):
                new_mask |= 1 << new
        if new_mask:
            remapped.append(new_mask)
    masks = _reduce_masks(remapped, (1 << len(remaining)) - 1)
    n = len(remaining)
    full = (1 << n) - 1
    nm = len(masks)

    choices = [[] for _ in range(n)]
    blocked = [0] * n
    deg = [0] * n
    for idx, mask in enumerate(masks):
        bits = mask
        while bits:
            bit = bits & -bits
            e = bit.bit_length() - 1
            choices[e].append((mask, idx))
            blocked[e] |= mask
            deg[e] += 1
            bits ^= bit
    for row in choices:
        row.sort(key=lambda pair: pair[0].bit_count(), reverse=True)

    unc = full
    ub = 0
    while unc:
        best = max(masks, key=lambda mask: (mask & unc).bit_count())
        unc &= ~best
        ub += 1

    P = [0] * n
    for idx, mask in enumerate(masks):
        byte = 1 << (8 * idx)
        bits = mask
        while bits:
            bit = bits & -bits
            P[bit.bit_length() - 1] += byte
            bits ^= bit
    G0 = int.from_bytes(
        bytes(mask.bit_count() for mask in masks),
        'little',
    )

    branch_order = sorted(
        range(n),
        key=lambda e: deg[e] - 0.5 * max(
            mask.bit_count() for mask, _ in choices[e]
        ),
    )
    order_bits = tuple((1 << e, e) for e in branch_order)
    max_size = max(mask.bit_count() for mask in masks)

    rem = full
    packed = 0
    while rem:
        bit = rem & -rem
        packed += 1
        rem &= ~blocked[bit.bit_length() - 1]
    lb = max(packed, (n + max_size - 1) // max_size)
    if lb >= ub:
        return selected + ub

    fail = {}

    def search(unc, budget, pop, G):
        if not unc:
            return True
        if budget <= 0 or fail.get(unc, -1) >= budget:
            return False

        gains = G.to_bytes(nm, 'little')
        mg = max(gains)
        if (pop + mg - 1) // mg > budget:
            fail[unc] = max(fail.get(unc, -1), budget)
            return False
        if sum(sorted(gains, reverse=True)[:budget]) < pop:
            fail[unc] = max(fail.get(unc, -1), budget)
            return False

        rem = unc
        packed = 0
        while rem:
            bit = rem & -rem
            packed += 1
            rem &= ~blocked[bit.bit_length() - 1]
        if packed > budget:
            fail[unc] = max(fail.get(unc, -1), budget)
            return False

        chosen = -1
        for bit, e in order_bits:
            if unc & bit:
                chosen = e
                break
        for mask, idx in choices[chosen]:
            cov = mask & unc
            if not cov:
                continue
            bits = cov
            decrement = 0
            while bits:
                bit = bits & -bits
                decrement += P[bit.bit_length() - 1]
                bits ^= bit
            if search(
                unc ^ cov,
                budget - 1,
                pop - gains[idx],
                G - decrement,
            ):
                return True

        fail[unc] = max(fail.get(unc, -1), budget)
        return False

    for K in range(lb, ub):
        if search(full, K, n, G0):
            return selected + K
    return selected + ub


def main():
    input_dir = Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input'))
    output_dir = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    input_path = next(input_dir.iterdir())
    values = list(map(int, input_path.read_bytes().split()))

    pos = 0
    cases = values[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        universe, count = values[pos], values[pos + 1]
        pos += 2
        subsets = []
        for _ in range(count):
            size = values[pos]
            pos += 1
            mask = 0
            for element in values[pos:pos + size]:
                mask |= 1 << element
            pos += size
            subsets.append(mask)
        answers.append(str(solve_case(universe, subsets)))

    output_dir.mkdir(parents=True, exist_ok=True)
    if input_path.name.endswith('.in'):
        output_name = input_path.name[:-3] + '.out'
    else:
        output_name = input_path.name + '.out'
    (output_dir / output_name).write_text('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
