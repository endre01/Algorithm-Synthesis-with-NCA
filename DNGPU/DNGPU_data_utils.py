# data_utils_torch.py
import math
import random
import sys
import time
import numpy as np
import os

# --- removed tensorflow imports entirely ---
# import tensorflow as tf
# from tensorflow.python.platform import gfile

# --------------------------------------------
# Global configuration
# --------------------------------------------
bins = []
all_tasks = [
    "sort", "kvsort", "id", "rev", "rev2", "incr", "add", "left",
    "right", "bmul", "mul", "dup", "badd", "qadd",
    "search", "qmul", "mulbcd"
]
forward_max = 401
log_filename = ""

train_counters = np.zeros(10000, dtype=np.int32)
test_counters = np.zeros(10000, dtype=np.int32)

def resetCounters():
    global train_counters, test_counters
    train_counters = np.zeros(10000, dtype=np.int32)
    test_counters = np.zeros(10000, dtype=np.int32)

resetCounters()

# --------------------------------------------
# Data structures for all tasks
# --------------------------------------------
train_set = {t: [[] for _ in range(10000)] for t in all_tasks}
test_set = {t: [[] for _ in range(10000)] for t in all_tasks}

# --------------------------------------------
# Utilities
# --------------------------------------------
def pad(l):
    for b in bins:
        if b >= l:
            return b
    return forward_max

def collectBins():
    """Move shorter sequences into appropriate bins and add short padding examples."""
    max_length = bins[-1]
    for task in all_tasks:
        for l in range(max_length):
            bin_length = pad(l)
            if bin_length != l:
                cur_train = train_set[task]
                cur_test = test_set[task]
                cur_train[bin_length] += cur_train[l]
                cur_test[bin_length] += cur_test[l]
                cur_train[l] = []
                cur_test[l] = []

    # Add shorter examples (5%) to each higher bin
    for task in all_tasks:
        for ind in range(1, len(bins)):
            small_count = len(train_set[task][bins[ind]]) // 20
            for _ in range(small_count):
                smaller_bin = bins[random.randint(0, ind - 1)]
                if not train_set[task][smaller_bin]:
                    continue
                item = random.choice(train_set[task][smaller_bin])
                train_set[task][bins[ind]].append(item)

    # Shuffle
    for task in all_tasks:
        for l in bins:
            random.shuffle(train_set[task][l])
            random.shuffle(test_set[task][l])

# --------------------------------------------
# Numeric helpers
# --------------------------------------------
def to_base(num, b, l=1):
    assert num >= 0
    ans = []
    while num:
        ans.append(num % b)
        num //= b
    while len(ans) < l:
        ans.append(0)
    return ans

def tobcd(num):
    res = []
    for digit in num:
        bin_digit = to_base(digit, 2, 4)
        bin_digit[3] += 2  # end marker
        res += bin_digit
    return res

def add(n1, n2, base=10):
    k = max(len(n1), len(n2)) + 1
    d1 = n1 + [0] * (k - len(n1))
    d2 = n2 + [0] * (k - len(n2))
    res = []
    carry = 0
    for i in range(k):
        s = d1[i] + d2[i] + carry
        if s < base:
            res.append(s)
            carry = 0
        else:
            res.append(s - base)
            carry = 1
    while res and res[-1] == 0:
        res = res[:-1]
    return res or [0]

# --------------------------------------------
# Data generation core
# --------------------------------------------
def rand_pair(l, task):
    k = (l - 1) // 2
    if task == "mulbcd":
        k = (l - 1) // 8
    base = 10
    if task[0] == "b":
        base = 2
    if task[0] == "q":
        base = 4
    d1 = [np.random.randint(base) for _ in range(k)]
    d2 = [np.random.randint(base) for _ in range(k)]
    if task in ["add", "badd", "qadd"]:
        res = add(d1, d2, base)
    elif task in ["mul", "bmul", "qmul", "mulbcd"]:
        d1n = sum(d * (base ** i) for i, d in enumerate(d1))
        d2n = sum(d * (base ** i) for i, d in enumerate(d2))
        if task == "bmul":
            res = to_base(d1n * d2n, base, l)
        elif task == "mul":
            res = [int(x) for x in reversed(str(d1n * d2n))]
        elif task == "qmul":
            res = to_base(d1n * d2n, base, l)
        elif task == "mulbcd":
            res = tobcd(to_base(d1n * d2n, base, k * 2))
            d1 = tobcd(d1)
            d2 = tobcd(d2)
    else:
        sys.exit()
    sep = [12] if task not in ["add", "badd", "qadd"] else [11]
    inp = [d + 1 for d in d1] + sep + [d + 1 for d in d2]
    return inp, [r + 1 for r in res]

def rand_dup_pair(l, nclass):
    k = l // 2
    x = [np.random.randint(nclass - 1) + 1 for _ in range(k)]
    inp = x + [0] * (l - k)
    res = x + x + [0] * (l - 2 * k)
    return inp, res

def rand_rev2_pair(l, nclass):
    inp = [(np.random.randint(nclass - 1) + 1,
            np.random.randint(nclass - 1) + 1) for _ in range(l // 2)]
    res = [i for i in reversed(inp)]
    return [x for p in inp for x in p], [x for p in res for x in p]

def rand_search_pair(l, nclass):
    inp = [(np.random.randint(nclass - 1) + 1,
            np.random.randint(nclass - 1) + 1) for _ in range((l - 1) // 2)]
    q = np.random.randint(nclass - 1) + 1
    res = 0
    for (k, v) in reversed(inp):
        if k == q:
            res = v
    return [x for p in inp for x in p] + [q], [res]

def rand_kvsort_pair(l, nclass):
    keys = [(np.random.randint(nclass - 1) + 1, i) for i in range(l // 2)]
    vals = [np.random.randint(nclass - 1) + 1 for _ in range(l // 2)]
    kv = [(k, vals[i]) for (k, i) in keys]
    sorted_kv = [(k, vals[i]) for (k, i) in sorted(keys)]
    return [x for p in kv for x in p], [x for p in sorted_kv for x in p]

def spec(inp, task, nclass):
    if task == "sort": return sorted(inp)
    if task == "id": return inp
    if task == "rev": return list(reversed(inp))
    if task == "incr":
        carry = 1
        res = []
        for i in range(len(inp)):
            if inp[i] + carry < nclass:
                res.append(inp[i] + carry)
                carry = 0
            else:
                res.append(1)
                carry = 1
        return res
    if task == "left": return [inp[0]]
    if task == "right": return [inp[-1]]
    if task == "left-shift": return [inp[l - 1] for l in range(len(inp))]
    if task == "right-shift": return [inp[l + 1] for l in range(len(inp))]
    print_out("Unknown spec for task " + str(task))
    sys.exit()

def get_input_output_pair(l, task, nclass):
    if task in ["add", "badd", "qadd", "bmul", "mul", "qmul", "mulbcd"]:
        return rand_pair(l, task)
    if task == "dup":
        return rand_dup_pair(l, nclass)
    if task == "rev2":
        return rand_rev2_pair(l, nclass)
    if task == "search":
        return rand_search_pair(l, nclass)
    if task == "kvsort":
        return rand_kvsort_pair(l, nclass)
    i = [np.random.randint(nclass - 1) + 1 for _ in range(l)]
    t = spec(i, task, nclass)
    return i, t

def init_data(task, length, nbr_cases, nclass):
    init_data_1(task, length, nbr_cases, nclass, train_set)
    init_data_1(task, length, nbr_cases, nclass, test_set)

def init_data_1(task, length, nbr_cases, nclass, cur_set):
    cur_set[task][length] = []
    l = length
    inputSet = set()
    case_count = 0
    trials = 0
    cur_time = time.time()
    total_time = 0

    while case_count < nbr_cases and trials < 20:
        total_time += time.time() - cur_time
        cur_time = time.time()
        if l > 10000 and case_count % 100 == 1:
            print_out("  avg gen time %.4f s" % (total_time / float(case_count)))


        i, t = get_input_output_pair(l, task, nclass)
        i_tuple = tuple(i)
        if len(i) == l and i_tuple not in inputSet:
            inputSet.add(i_tuple)
            cur_set[task][len(i)].append([i, t])
            case_count += 1
            trials = 0
        else:
            trials += 1

# --------------------------------------------
# Symbols
# --------------------------------------------
def to_symbol(i):
    """Convert ids to text."""
    if i == 0: return ""
    if i == 11: return "+"
    if i == 12: return "*"
    return str(i-1)

def to_id(s):
    """Covert text to ids."""
    if s == "+": return 11
    if s == "*": return 12
    return int(s) + 1




# --------------------------------------------
# Data access
# --------------------------------------------
def get_batch(max_length, batch_size, do_train, task, offset=None, preset=None):
    inputs, targets = [], []
    length = max_length
    cur_set = test_set[task]
    counters = test_counters
    
    if preset is None:
        cur_set = test_set[task]
        counters = test_counters
        if do_train:
            cur_set = train_set[task]
            counters = train_counters
        while not cur_set[length]:
            length -= 1
    
    for b in range(batch_size):
        if preset is None:
            cur_ind = counters[length]
            elem = cur_set[length][cur_ind]
            cur_ind += 1
            if cur_ind >= len(cur_set[length]):
                random.shuffle(cur_set[length])
                cur_ind = 0
            counters[length] = cur_ind
            if offset is not None and offset + b < len(cur_set[length]):
                elem = cur_set[length][offset + b]
        else:
            elem = preset
        inp, target = elem[0], elem[1]
        assert len(inp) <= length
        inputs.append(inp + [0] * (max_length - len(inp)))
        targets.append(target + [0] * (max_length - len(target)))
    
    return inputs, targets

# --------------------------------------------
# Logging / accuracy utilities
# --------------------------------------------
def print_out(s, newline=True):
    if log_filename:
        with open(log_filename, "a") as f:
            f.write(s + ("\n" if newline else ""))
    sys.stdout.write(s + ("\n" if newline else ""))
    sys.stdout.flush()

def accuracy(inpt, output, target, batch_size, nprint, pad_token=0):
    """
    Calculate output accuracy given target, optionally ignoring padding.
    Prints up to `nprint` examples with errors.

    Args:
        inpt:      list/array of input sequences
        output:    list/array of output sequences
        target:    list/array of target sequences
        batch_size: number of sequences
        nprint:     number of mismatched examples to print
        pad_token:  value used for padding (ignored in accuracy)
    Returns:
        errors, total, num_error_seqs
    """
    assert nprint <= batch_size, "nprint must not exceed batch_size"

    errors, total, seq = 0, 0, [0] * batch_size

    for l in range(len(output[0])):
        for b in range(batch_size):
            if target[b][l] != pad_token:  # skip padding positions
                total += 1
                if output[b][l] != target[b][l]:
                    seq[b] = 1
                    errors += 1

    e = 0
    for _ in range(min(nprint, sum(seq))):
        while e < batch_size and seq[e] == 0:
            e += 1
        if e >= batch_size:
            break
        print_out(
            "    i: " + " ".join(map(str, inpt[e])) + "\n"
            "    o: " + " ".join(map(str, output[e])) + "\n"
            "    t: " + " ".join(map(str, target[e])) + "\n"
        )
        e += 1

    return errors, total, sum(seq)


def safe_exp(x):
    if x < 10:
        perp = math.exp(x)
        return min(perp, 10000)
    return 10000
