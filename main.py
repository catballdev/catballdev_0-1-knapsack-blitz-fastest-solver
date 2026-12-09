"""以 all-fit/top-k 約簡、SWAR 容量與價值 DP、有界 B&B、packed MITM 及精確 Pareto fallback 求解；並穩健選取輸入檔。"""

import os


_PATTERNS = {}


def _patterns(lanes, width):
    """回傳固定 lane 寬度下的重複位元圖樣，並快取小型圖樣。"""
    key = (lanes, width)
    cached = _PATTERNS.get(key)
    if cached is not None:
        return cached
    bits = lanes * width
    full = (1 << bits) - 1
    repunit = full // ((1 << width) - 1)
    guards = repunit << (width - 1)
    result = (repunit, full, guards)
    if bits <= 131072 and len(_PATTERNS) < 256:
        _PATTERNS[key] = result
    return result


def _capacity_dp(weights, values, capacity, total_value):
    """每個 lane 存一個容量的最大值，並行更新所有容量。"""
    width = total_value.bit_length() + 1
    lanes = capacity + 1
    repunit, full, guards = _patterns(lanes, width)
    dp = 0
    for weight, value in zip(weights, values):
        shift = weight * width
        candidate = ((dp + value * repunit) << shift) & full
        hits = ((candidate | guards) - dp) & guards
        choose = hits - (hits >> (width - 1))
        dp ^= (dp ^ candidate) & choose
    return (dp >> (capacity * width)) & ((1 << width) - 1)


def _value_dp(weights, values, capacity, total_value, total_weight):
    """每個 lane 存一個總值可達成的最小重量，並行取 lane-wise min。"""
    max_weight = max(weights)
    inf = total_weight + 1
    limit = inf + max_weight
    width = max(8, ((limit.bit_length() + 1 + 7) // 8) * 8)
    lanes = total_value + 1
    repunit, full, guards = _patterns(lanes, width)
    lane_mask = (1 << width) - 1
    dp = (inf * repunit) & (full ^ lane_mask)
    range_masks = {}
    for weight, value in zip(weights, values):
        shift = value * width
        candidate = ((dp + weight * repunit) << shift) & full
        range_mask = range_masks.get(value)
        if range_mask is None:
            range_mask = ((full >> shift) << shift) & ~guards
            range_masks[value] = range_mask
        hits = ((dp | guards) - candidate) & guards
        choose = (hits - (hits >> (width - 1))) & range_mask
        dp ^= (dp ^ candidate) & choose

    hits = ((capacity * repunit | guards) - dp) & guards
    return (hits.bit_length() - width) // width


def _density_order(weights, values):
    """先以 float 快排，再用交叉乘法修正所有相鄰逆序。"""
    items = sorted(zip(weights, values), key=lambda item: item[1] / item[0], reverse=True)
    for index in range(1, len(items)):
        item = items[index]
        position = index
        while position and items[position - 1][1] * item[0] < item[1] * items[position - 1][0]:
            items[position] = items[position - 1]
            position -= 1
        items[position] = item
    return items


def _core_size(items, capacity, greedy_value, prefix_weight, prefix_value, bisect_right):
    """以整數交叉乘法估計 fractional gap 內的 core 大小。"""
    count = len(items)
    break_index = bisect_right(prefix_weight, capacity) - 1
    if break_index >= count:
        return 0
    break_weight, break_value = items[break_index]
    remaining = capacity - prefix_weight[break_index]
    gap_numerator = (
        (prefix_value[break_index] - greedy_value) * break_weight
        + remaining * break_value
    )
    if gap_numerator <= 0:
        return 0
    size = 0
    for weight, value in items:
        if abs(value * break_weight - break_value * weight) < gap_numerator:
            size += 1
    return size


def _branch_and_bound(weights, values, capacity, budget=2000, dp_fallback=False):
    """以整數分數背包上界搜尋；超出節點預算時回傳 None。"""
    from bisect import bisect_right

    items = _density_order(weights, values)
    count = len(items)
    prefix_weight = [0] * (count + 1)
    prefix_value = [0] * (count + 1)
    for i, (weight, value) in enumerate(items):
        prefix_weight[i + 1] = prefix_weight[i] + weight
        prefix_value[i + 1] = prefix_value[i] + value

    best = 0
    used = 0
    for weight, value in items:
        if used + weight <= capacity:
            used += weight
            best += value

    # 雙門檻避免僅因 core 大於 40 就放棄可由 B&B 快速證明的題目。
    if dp_fallback:
        core = _core_size(
            items, capacity, best, prefix_weight, prefix_value, bisect_right
        )
        if core > 40 and core * 2 > count:
            return None

    nodes = 0
    stack = [(0, 0, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        index, used_weight, current_value = pop()
        nodes += 1
        if nodes > budget:
            return None
        if current_value > best:
            best = current_value
        if index == count:
            continue

        remaining = capacity - used_weight
        base = prefix_weight[index]
        full_count = bisect_right(prefix_weight, base + remaining, index + 1) - 1
        bound = prefix_value[full_count] - prefix_value[index]
        left = remaining - (prefix_weight[full_count] - base)
        if full_count < count:
            weight, value = items[full_count]
            bound += left * value // weight
        if current_value + bound <= best:
            continue

        weight, value = items[index]
        push((index + 1, used_weight, current_value))
        if weight <= remaining:
            push((index + 1, used_weight + weight, current_value + value))
    return best


def _mitm(weights, values, capacity):
    """以高位重量、低位價值打包列舉兩半子集，再合併 Pareto 前緣。"""
    from bisect import bisect_right

    count = len(weights)
    split = count // 2
    total_value = sum(values)
    value_bits = total_value.bit_length() + 1
    value_mask = (1 << value_bits) - 1

    def enumerate_half(start, end):
        subsets = [0]
        for i in range(start, end):
            code = (weights[i] << value_bits) | values[i]
            subsets.extend([code + subset for subset in subsets])
        return subsets

    left = enumerate_half(0, split)
    right = enumerate_half(split, count)
    right.sort()
    frontier_weights = []
    frontier_values = []
    best_value = -1
    for code in right:
        value = code & value_mask
        if value > best_value:
            frontier_weights.append(code >> value_bits)
            frontier_values.append(value)
            best_value = value

    best = 0
    frontier_weights_local = frontier_weights
    frontier_values_local = frontier_values
    capacity_local = capacity
    bisect_right_local = bisect_right
    for code in left:
        left_weight = code >> value_bits
        if left_weight > capacity_local:
            continue
        left_value = code & value_mask
        limit = capacity_local - left_weight
        position = bisect_right_local(frontier_weights_local, limit)
        if position:
            value = left_value + frontier_values_local[position - 1]
            if value > best:
                best = value
    return best


def _pareto_frontier(weights, values, capacity):
    """以精確 Pareto 前緣處理題目保證以外的超大 DP 成本。"""
    frontier = [(0, 0)]
    for weight, value in zip(weights, values):
        shifted = [
            (old_weight + weight, old_value + value)
            for old_weight, old_value in frontier
            if old_weight + weight <= capacity
        ]
        merged = []
        i = j = 0
        best_value = -1
        while i < len(frontier) or j < len(shifted):
            if j == len(shifted) or (
                i < len(frontier) and frontier[i][0] < shifted[j][0]
            ):
                weight_now, value_now = frontier[i]
                i += 1
            elif i == len(frontier) or shifted[j][0] < frontier[i][0]:
                weight_now, value_now = shifted[j]
                j += 1
            else:
                weight_now = frontier[i][0]
                value_now = max(frontier[i][1], shifted[j][1])
                i += 1
                j += 1
            if value_now > best_value:
                merged.append((weight_now, value_now))
                best_value = value_now
        frontier = merged
    return frontier[-1][1]


def _solve(weights, values, capacity):
    """先套用精確快路徑，再依成本選擇精確演算法。"""
    if not weights or capacity == 0:
        return 0
    max_weight = max(weights)
    if max_weight <= capacity and min(values) > 0:
        total_weight = sum(weights)
        total_value = sum(values)
    else:
        usable = [(w, v) for w, v in zip(weights, values) if w <= capacity and v > 0]
        if not usable:
            return 0
        weights = [item[0] for item in usable]
        values = [item[1] for item in usable]
        total_weight = sum(weights)
        total_value = sum(values)

    if total_weight <= capacity:
        return total_value

    if capacity <= 4000 and len(weights) > max(128, 2 * capacity):
        buckets = [[] for _ in range(capacity + 1)]
        for weight, value in zip(weights, values):
            buckets[weight].append(value)
        reduced_weights = []
        reduced_values = []
        for weight, bucket in enumerate(buckets):
            if bucket:
                bucket.sort(reverse=True)
                limit = capacity // weight
                for value in bucket[:limit]:
                    reduced_weights.append(weight)
                    reduced_values.append(value)
        weights = reduced_weights
        values = reduced_values
        total_weight = sum(weights)
        total_value = sum(values)
        if total_weight <= capacity:
            return total_value

    count = len(weights)
    capacity_cost = count * capacity
    value_cost = count * total_value
    best_dp_cost = min(capacity_cost, value_cost)

    if count > 30 and best_dp_cost > 2_000_000:
        result = _branch_and_bound(weights, values, capacity, budget=100_000)
        if result is not None:
            return result
        return _pareto_frontier(weights, values, capacity)

    if count <= 30:
        half_cost = (1 << (count // 2)) + (1 << (count - count // 2))
        if capacity_cost <= value_cost and capacity_cost <= half_cost:
            selected = "capacity"
        elif value_cost <= half_cost:
            selected = "value"
        else:
            selected = "mitm"
    else:
        selected = "capacity" if capacity_cost <= value_cost else "value"

    if best_dp_cost > 20_000 and count >= 16:
        result = _branch_and_bound(
            weights, values, capacity, budget=2000,
            dp_fallback=(selected != "mitm"),
        )
        if result is not None:
            return result

    if selected == "capacity":
        return _capacity_dp(weights, values, capacity, total_value)
    if selected == "value":
        return _value_dp(weights, values, capacity, total_value, total_weight)
    if selected == "mitm":
        return _mitm(weights, values, capacity)
    raise AssertionError("unreachable dispatch")


def main():
    """優先排序選取普通 .in 檔，無 .in 時用第一個普通檔並寫出同基名 .out。"""
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    input_files = sorted(
        name
        for name in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, name))
    )
    if not input_files:
        raise FileNotFoundError(f"no input file in {input_dir}")
    input_name = next(
        (name for name in input_files if name.endswith(".in")), input_files[0]
    )
    input_path = os.path.join(input_dir, input_name)
    with open(input_path, "rb") as source:
        numbers = list(map(int, source.read().split()))

    case_count = numbers[0]
    position = 1
    answers = []
    for _ in range(case_count):
        count = numbers[position]
        capacity = numbers[position + 1]
        position += 2
        end = position + 2 * count
        weights = numbers[position:end:2]
        values = numbers[position + 1:end:2]
        position = end

        answers.append(_solve(weights, values, capacity))

    os.makedirs(output_dir, exist_ok=True)
    output_name = os.path.splitext(input_name)[0] + ".out"
    output_path = os.path.join(output_dir, output_name)
    with open(output_path, "wb") as target:
        target.write(("\n".join(map(str, answers)) + "\n").encode("ascii"))
    os.chmod(output_path, 0o644)


if __name__ == "__main__":
    main()
