import itertools
import numpy as np
from collections import defaultdict

import utils.utils as utils
from data.data_core import*


# --------------------------------------------
# Data generation class
# --------------------------------------------
class GroupGenerator():
    """
    main data generation class

    it takes the data configuration in construction

    Data in general grouped based on the input data lengths (i,j)
    for example group[(i,j)] contains N amount of randomly generated data where each have two numbers of length i and j
    they can be later merged based on the grid formation

    for example: 
        Grid2DHristo writes the numbers on top of each other in the grid, so the generated groups can be merged based on max(i,j)
        Grid2S writes the numbers side by side in the grid, so the generated groups can be merged based on i+j

    generate_train_groups: generates data groups for training
        num_pairs, max_digits and min_digits are decided here, merge is an option

    generate_eval_groups: generates data groups for evaluation
        similar options with train groups except merge, eval groups are always merged for simplicity

    """

    def __init__(self,
                 task = "add", 
                 base = 2, 
                 grid = "2dHristo", 
                 out_to_grid = True,
                 h_pad_name = None,
                 h_pad_args = None, 
                 w_pad_name = None,
                 w_pad_args = None,
                 embedding = "one-hot", 
                 embed_dim = 24, 
                 out_to_embed = True):

        self.task = task          #name of task
        self.grid = grid          #name of grid
        self.embed = embedding    #name of embedding

        self.h_pad_func, self.w_pad_func = create_paddings(h_pad_name=h_pad_name, h_pad_args=h_pad_args, w_pad_name=w_pad_name, w_pad_args=w_pad_args)

        self.custom_task = create_task(task, base=base)
        self.custom_grid = create_grid(grid, w_pad_func=self.w_pad_func, h_pad_func=self.h_pad_func, out_to_grid=out_to_grid)
        self.custom_embed = create_embedding(embedding, base=base, embed_dim = embed_dim, out_to_embed=out_to_embed)


    def generate_train_groups(self, num_pairs, max_digits, min_digits=1, merge=False, embed=True, save=False, save_pth=None):
        """
        1-groups are created where each group contains num_pairs amount of (inp, out) pairs 
            (here, pairs are generated based on input lengths (i,j) where if num_pairs > 2^(i+j), then 2^(i+j) pairs are generated)
            inps are list of numbers [[...],[...],...,[...]] (or single number [...]), outs are numbers [...]

        2-groups are merged based on their grid requirements

        3-groups are mapped to grids each inp becomes a grid, and each out becomes either a grid or remains in a list format

        4-each grid (or number as list) embedded with a vector 
            (true for most of the time, only becomes false when the model uses attention layers which requires learned embeddings)

        5- the created data is saved
        
        """



        groups = generate_pairs_2inp(self.custom_task, num_pairs=num_pairs, max_digits=max_digits, min_digits=min_digits)

        if merge:
            groups = merge_groups(groups, self.task, self.grid)

        groups = self.custom_grid.all_groups_to_grid(groups)

        if embed:
            groups = self.custom_embed.all_groups_to_tensor(groups)

        if save:
            self.save_groups(groups, num_pairs, max_digits, min_digits, merge=merge, embed_dict=self.custom_embed.embed_dict(), eval=False, save_pth=save_pth)

        return groups
        

    def generate_eval_groups(self, num_pairs, max_digits, min_digits=1, embed=True, save=False, save_pth=None):
        """
        Same with train groups, except the groups are merged 
        
        """

        groups = generate_eval_pairs_2inp(self.custom_task, num_pairs=num_pairs, max_digits=max_digits, min_digits=min_digits)
        groups = merge_groups(groups, self.task, self.grid) # always merge in eval

        groups = self.custom_grid.all_groups_to_grid(groups)

        if embed:
            groups = self.custom_embed.all_groups_to_tensor(groups)

        if save:
            self.save_groups(groups, num_pairs, max_digits, min_digits, merge=True, embed_dict=self.custom_embed.embed_dict(), eval=True, save_pth=save_pth)


        return groups

    
    def save_groups(self, groups, num_pairs, max_digits, min_digits, merge, embed_dict, eval, save_pth=None):
        data_to_save = {
        "groups": groups,
        "task": self.task,
        "base": self.custom_task.base,
        "grid_type": self.grid,
        "embedder": self.embed,
        "num_pairs": num_pairs,
        "max_digits": max_digits,
        "min_digits": min_digits,
        "merged": merge,
        "num_samples": sum(len(v) for v in groups.values()),
        "embed_dict": embed_dict}

        if save_pth is None:
            if eval == False:
                save_pth = f"data_{self.task}_{self.base}_{num_pairs}_{max_digits}.pt"
            else:
                save_pth = f"data_{self.task}_{self.base}_{num_pairs}_{max_digits}_eval.pt"
        torch.save(data_to_save, save_pth)






# --------------------------------------------
# Input-Output pairs generation
# --------------------------------------------
def single_random_pair(task, *digits):
    """
    returns one input output pair as lists of digits of a given task
        
    input  : number of digits of each input number - digits
    output : inp, out
    
    inp [[...], [...], ... ,[...]]
    out [...]

    [...] : contains digits in self.base
  
    """

    inp = []

    for digit in digits:
        num_as_list = np.random.randint(0, task.base, size = digit).tolist()
        inp.append(num_as_list)
        
    out = task(*inp)
    if task.name == "add":
        out = ([-1] * (max(digits) + len(digits) - len(out) - 1)) + out # inp sizes i, j -> out size max(i, j) + 1
    elif task.name == "mul":
        out = ([-1] * (sum(digits) - len(out))) + out #inp sizes i, j -> out size i+j

    return inp, out


def multi_random_pairs(task, num_pairs, *digits):
    """
    returns num_pairs randomly generated input output pairs
    as described in "generate_single_pair"

    """
    group = {}

    while len(group) < num_pairs:
        inp, out = single_random_pair(task, *digits)

        # canonical string
        key = " ".join("-".join(map(str, seq)) for seq in inp)

        # stored value is the actual (inp, out)
        group[key] = (inp, out)

    return list(group.values())


def multi_random_pairs_retake_allowed(task, num_pairs, *digits):
    
    group = []
    for _ in range(num_pairs):
        group.append(single_random_pair(task, *digits))

    return group


def all_pairs(task, *digits):
    """
    returns all pairs of given digit lengths
    
    """

    ranges = [range(task.base**digit) for digit in digits]
    combs = itertools.product(*ranges)

    group = []

    for inp_nums in combs:
        
        inp = []
        for num, digit in zip(inp_nums, digits):
            num_as_list = int_to_digits(num, task.base) 
            num_as_list = ([0] * (digit - len(num_as_list))) + num_as_list 
            inp.append(num_as_list)

        out = task(*inp)
        if task.name == "add":
            out = ([-1] * (max(digits) + len(digits) - len(out) - 1)) + out # inp sizes i, j -> out size max(i, j) + 1
        elif task.name == "mul":
            out = ([-1] * (sum(digits) - len(out))) + out #inp sizes i, j -> out size i+j
        
        group.append((inp, out))

    return group


def generate_pairs_2inp(task, num_pairs, max_digits, min_digits=1):
    """
    Generates num_pairs amount of in-out samples for each (i,j)
    where 1 <= i,j <= M

    A single sample (inp, out): 
        inp = [inp_1, inp_2]; inp_1 list of length i and inp_2 list of length j
        out; list of length max(i,j)+1 or i+j+1 based on grid type

    dictionary groups: 
        groups[(i,j)] = [sample1, sample2, ...]; list of length min(num_pairs, base^(i+j))  
    
    Warning: it generates num_pairs * max_digits^2 amount of pairs, dont use large max_digits values

    """

    combs = itertools.product(range(min_digits, max_digits+1), range(min_digits, max_digits+1))

    groups = {}

    for (i, j) in combs:
        if num_pairs < task.base**(i + j):
            groups[(i,j)] = multi_random_pairs(task, num_pairs, i, j)
        else:
            groups[(i,j)] = all_pairs(task, i, j)

    return groups


# --------------------------------------------
# Input-Output pairs for evaluation generation
# --------------------------------------------


def generate_eval_pairs_2inp(task, num_pairs, max_digits, min_digits=1):
    """
    for each digit 1 <= i <= max_digits, generates num_pairs (inp, out) pairs 
    inp contains two numbers, one has i digits other has <= i digits

    """

    pairs = num_pairs//2

    groups = {}
    
    if min_digits == 1:
        inp1, out1 = single_random_pair(task, 1, 1)
        groups[(1,1)] = [(inp1, out1)]

    for num1_digits in range(min_digits, max_digits+1):

        l1 = []
        l2 = []
        count1 = min(pairs, num1_digits)
        count2 = min(pairs, num1_digits-1)

        while count1 > 0:
            num2_digits = np.random.randint(1, num1_digits+1)
            if num2_digits not in l1:
                l1.append(num2_digits)
                inp, out = single_random_pair(task, num1_digits, num2_digits)
                groups[(num1_digits, num2_digits)] = [(inp, out)]
                count1 = count1 - 1

        while count2 > 0:
            num2_digits = np.random.randint(1, num1_digits) # to avoid collision when num2_digits = num1_digits in both l1 and l2
            if num2_digits not in l2:
                l2.append(num2_digits)
                inp, out = single_random_pair(task, num2_digits, num1_digits)
                groups[(num2_digits, num1_digits)] = [(inp, out)]
                count2 = count2 - 1

    return groups


# --------------------------------------------
# Merging Groups
# --------------------------------------------
def merge_groups(groups, task, grid_type):
    """
    For each key in groups, it merges with desired condition.
    Example:
        keys are in format (i, j)
        merge_groups(groups, "2d") returns new groups with 
        keys are integers 
        (i1, j1) and (i2, j2) mapped to same key based on the grid type
    
    """

    if grid_type in ("1d", "2d", None):
        merge_condition = lambda x: sum(x) + len(x) - 1
    elif grid_type == "2dHristo":
        if task == "add":
            merge_condition = lambda x: max(x) + 1
        elif task == "mul":
            merge_condition = lambda x: sum(x)
    else:
        raise ValueError(f"Unknown tape: {grid_type}")

    new_groups = defaultdict(list)
    
    for key, val in groups.items():
        new_key = merge_condition(key)
        new_groups[new_key].extend(val)
    
    return dict(new_groups)



# --------------------------------------------
# Pad Functions
# --------------------------------------------
def create_paddings(h_pad_name=None, h_pad_args=None, w_pad_name=None, w_pad_args=None):
    """
    Creates padding functions
    """

    if h_pad_name is None:
        h_pad_func = None
    else: 
        if h_pad_args is None:
            h_pad_func = utils.create_function(h_pad_name)
        else:
            h_pad_func = utils.create_function(h_pad_name, **h_pad_args)

    if w_pad_name is None:
        w_pad_func = None
    else: 
        if w_pad_args is None:
            w_pad_func = utils.create_function(w_pad_name)
        else:
            w_pad_func = utils.create_function(w_pad_name, **w_pad_args)

    return h_pad_func, w_pad_func
    


# --------------------------------------------
# Deciding Input Size
# --------------------------------------------
def decide_inp_size(key, task, grid):
    """
    same inp_size decision sued in grid classes, 
    this one is used for model where the model recurse over the grid t(inp_size) amount of times
    
    """

    if isinstance(key, tuple):
        if grid == "2dHristo":
            if task == "add":
                inp_size = max(key) + 1
            elif task == "mul":
                inp_size = sum(key)
        elif grid in ["2d", "1d"]:
            inp_size = sum(key) + len(key) - 1
        else:
            raise ValueError("No such grid type exists!")
    
    elif isinstance(key, int):
        inp_size = key

    else:
        raise ValueError("No such key type exists!")
    
    return inp_size





# --------------------------------------------
# Sample Single Batch where i, j < l
# --------------------------------------------

def sample_single_batch(task, grid, embed, level, batch_size):

    
    i, j = np.random.randint(1, level+1), np.random.randint(1, level+1)
    

    if batch_size < task.base**(i + j):
        batch_list = multi_random_pairs(task, batch_size, i, j)
    else:
        batch_list = all_pairs(task, i, j)

    batch_list_grid = grid.group_to_grid(batch_list)
    batch_list_tensor = embed.group_to_tensor(batch_list_grid)

    inp_batch = torch.stack([inp for inp, out in batch_list_tensor], dim=0)
    out_batch = torch.stack([out for inp, out in batch_list_tensor], dim=0)

    batch_key = (i, j)

    return inp_batch, out_batch, batch_key



    





