from abc import ABC, abstractmethod
from math import prod

import numpy as np
import torch
import torch.nn.functional as F

from utils.utils import*


# --------------------------------------------
# Task Mechanism
# --------------------------------------------

class Task(ABC):
    """
    Abstract Class for defining a task

    task = create_task(name = ..., base = ..)
    out = task(in1, in2, ...,)

    out and each in are lists of digits under task.base
    where the most significant bit is the first element in the list
    """


    def __init__(self, base=2):
        self.base = base

    registry = {}
    def __init_subclass__(cls, task_name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if task_name:
            Task.registry[task_name] = cls

    @abstractmethod
    def __call__(self, *inps): 
        pass


class AdditionTask(Task, task_name="add"):
    def __init__(self, base=2):
        super().__init__(base)
        self.name = "add" #used for accessing the class name later

    def __call__(self, *inps):
        """
        task = create_task(name = add, base = ..)
        out = task(in1, in2, ...,)

        out and each int are lists of digits under task.base
        where the most significant bit is the first element in the list

        Example:
            addition_task = create_task(name="add", base=2)
            addition_task([1, 0], [1, 1, 1]) 
            returns [1, 0, 0, 1]
        """

        if len(inps) < 2:
            raise ValueError("number of arguments must be at least 2 for this task") 

        else:
            nums = [digits_to_int(inp, self.base) for inp in inps]
            res =  sum(nums)
            return int_to_digits(res, self.base)


    
class MultiplicationTask(Task, task_name="mul"):
    def __init__(self, base=2):
        super().__init__(base)
        self.name = "mul" #used for accessing the class name later

    def __call__(self, *inps):
        """
        task = create_task(name = "mul", base = ..)
        out = task(in1, in2, ...,)

        out and each int are lists of digits under task.base
        where the most significant bit is the first element in the list

        Example:
            mul_task = create_task(name="mul", base=2)
            mul_task([1, 0], [1, 1, 1]) 
            returns [1, 1, 1, 0]
        """
        if len(inps) < 2:
            raise ValueError("number of arguments must be at least 2 for this task") 

        else:
            nums = [digits_to_int(inp, self.base) for inp in inps]
            res =  prod(nums)
            return int_to_digits(res, self.base)


def create_task(name, **kwargs):
    """
    Function for creating a task

    exapmle: task = create_task(name="add", base=2)
    """
    return Task.registry[name](**kwargs)


# --------------------------------------------
# Automata Grid 
# --------------------------------------------

class Grid(ABC):
    """
    Abstract class for defining a grid

    Designed for taking data in 'groups'

    Data from a group mapped to 1D/2D grids of the same size

    """
        
    registry = {}
    def __init_subclass__(cls, grid_name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if grid_name:
            Grid.registry[grid_name] = cls

    @abstractmethod
    def decide_dims(self, inp_len, *pads):
        """
        Decides the size of grids based on input length (or output length) and paddings
        if paddings are given to be None, than it uses self.pad_func to decide the paddings
        else, it uses the given values

        """
        pass

    #@abstractmethod
    #def seq_to_grid(self, seq, *args):
    #    pass

    @abstractmethod
    def group_to_grid(self, group, *pads): #mapping a single group to grids
        pass

    def all_groups_to_grid(self, groups, *pads): #mapping all groups to their determined grids

        grid_groups = {}
        for key, group in groups.items():
            grid_group = self.group_to_grid(group, *pads)
            grid_groups[key] = grid_group

        return grid_groups




class Grid1D(Grid, grid_name="1d"):
    """
    given a list of lists returns a 1D grid

    example:
        inp = [[1, 0], [1]], w = 2
       
        -> [0 0 2 1 0 2 0 0] 
                    
    +1 added to all input vectors in order to distinguish 
    0s of digits from the 0s of paddings

    """ 

    def __init__(self, pad_func=None, out_to_grid=False):

        if pad_func == None:
            pad_func = create_function("log",base=2)
        
        self.pad_func = pad_func #adds padding to each side of the grid, pads are depend to input size

        self.out_to_grid = out_to_grid # if True, converts out seq into grid as well


    def decide_dims(self, inp_len, width=None):

        if width == None:
            width = self.pad_func(inp_len)
        if width < 0:
            raise ValueError("padding most be non-negative")

        return width


    
    def seq_to_grid(self, seq, w, total_width):
        """
        maps the given numbers to a grid
        seq could be a single number [...] or list of numbers [[...],[...],...,[...]]
        where each [...] represents a number

        output will always be a single grid which contains the given numbers in seq
        
        """
        grid = np.zeros((total_width), dtype=int)

        if isinstance(seq[0], list): # if seq is list of lists

            current_col = w
            for num in seq:
                grid[current_col:current_col + len(num)] = [(digit + 1) for digit in num]
                current_col += len(num) + 1  # +1 for single separation

        elif isinstance(seq[0], int): # if seq is single list
            num = seq
            grid[total_width-w-len(num):total_width-w] = [(digit+1) for digit in num]
            
        return grid


    def group_to_grid(self, group, width=None):
        """
        maps each element in the group to grid
        in a group, grid sizes are the same
        
        each group contains (inp, out) pairs
        inp can contain a single number ([...]) or multiple numbers ([[...],[...],...,[...]])
        out is always a single number ([...])

        inputs are always map to grid
        outs are only map to grid when self.out_to_gird = True, in that case out grids also share the same dimension sizes with input grids

        outs are used for training, if the loss will only calculate besd on the output numbers instead of the whole grid, they wont placed in the grid
        
        returns again a group with (inp, out) pairs, inp becomes a 1D grid and out either stays the same or also becomes 1D grid
        """

        inp_len = sum(len(num) for num in group[0][0]) + (len(group[0][0]) - 1)

        w = self.decide_dims(inp_len, width)
        
        total_width = inp_len + 2*w
        

        grid_group = []

        for (inp, out) in group:

            inp_grid = self.seq_to_grid(inp, w, total_width)

            if self.out_to_grid:
                out_grid = self.seq_to_grid(out, w, total_width)
            else:
                out_grid = np.array([(digit + 1) for digit in out])
            
            grid_group.append((inp_grid, out_grid))

            
        return grid_group



class Grid2D(Grid, grid_name="2d"):
    """
    given a list of lists returns a 2D grid

    example:
        inp = [[1, 0], [1]], w = 1, h = 1

          [[0 0 0 0 0 0] 
        -> [0 2 1 0 2 0] 
           [0 0 0 0 0 0]] 

    +1 added to all input vectors in order to distinguish 
    0s of digits from the 0s of paddings

    """ 

    def __init__(self, w_pad_func=None, h_pad_func=None,  out_to_grid=False):

        if w_pad_func == None:
            w_pad_func = create_function("linear", scale=2, offset=3)

        if h_pad_func == None:
            h_pad_func = create_function("linear", scale=2, offset=3)
        
        self.w_pad_func = w_pad_func
        self.h_pad_func = h_pad_func

        self.out_to_grid = out_to_grid

    def decide_dims(self, inp_len, width=None, height=None):

        if width == None:
            width = self.w_pad_func(inp_len)
        if height == None:
            height = self.h_pad_func(inp_len)

        if width < 0 or height < 0:
            raise ValueError("paddings most be non-negative")

        return width, height


    def seq_to_grid(self, seq, h, w, total_height, total_width):
        """
        maps the given numbers to a grid
        seq could be a single number [...] or list of numbers [[...],[...],...,[...]]
        where each [...] represents a number

        output will always be a single grid which contains the given numbers in seq
        
        """
        grid = np.zeros((total_height, total_width), dtype=int)

        if isinstance(seq[0], list): # if seq is list of lists

            current_col = w
            for num in seq:
                grid[h, current_col:current_col + len(num)] = [(digit + 1) for digit in num]
                current_col += len(num) + 1  # +1 for single separation

        elif isinstance(seq[0], int): # if seq is single list
            num = seq
            grid[h, total_width-w-len(num) : total_width-w] = [(digit+1) for digit in num]

        else:
            raise TypeError("No such number type to write over the grid")
            
        return grid


    def group_to_grid(self, group, width=None, height=None):
        """
        maps each element in the group to grid
        in a group, grid sizes are the same
        
        each group contains (inp, out) pairs
        inp can contain a single number ([...]) or multiple numbers ([[...],[...],...,[...]])
        out is always a single number ([...])

        inputs are always map to grid
        outs are only map to grid when self.out_to_gird = True, in that case out grids also share the same dimension sizes with input grids

        outs are used for training, if the loss will only calculate besd on the output numbers instead of the whole grid, they wont placed in the grid
        
        returns again a group with (inp, out) pairs, inp becomes a 2D grid and out either stays the same or also becomes 2D grid
        """

        inp_len = sum(len(num) for num in group[0][0]) + (len(group[0][0]) - 1)

        w, h = self.decide_dims(inp_len, width, height)
        
        total_width = inp_len + 2*w
        total_height = 1 + 2*h

        grid_group = []

        for (inp, out) in group:
            inp_grid = self.seq_to_grid(inp, h, w, total_height, total_width)

            if self.out_to_grid:
                out_grid = self.seq_to_grid(out, h, w, total_height, total_width)
            else:
                out_grid = np.array([(digit + 1) for digit in out])
            
            grid_group.append((inp_grid, out_grid))

            
        return grid_group



class Grid2DHristo(Grid, grid_name="2dHristo"):
    """

    example:
        inp = [[1, 0], [1]], w = 1, h = 1

          [[0 0 0 0] 
        -> [0 2 1 0] 
           [0 0 2 0] 
           [0 0 0 0]] 

    +1 added to all input vectors in order to distinguish 
    0s of digits from the 0s of paddings

    """ 

    def __init__(self, w_pad_func=None, h_pad_func=None, out_to_grid=False):

        if w_pad_func == None:
            w_pad_func = create_function("linear", offset=3)

        if h_pad_func == None:
            h_pad_func = create_function("linear", offset=3)
        
        self.w_pad_func = w_pad_func
        self.h_pad_func = h_pad_func

        self.out_to_grid = out_to_grid

    def decide_dims(self, out_len, width=None, height=None):
        """
        In this setup, 
        
        Decide the paddings based on out_len


        """

        if width == None:
            width = self.w_pad_func(out_len)
        if height == None:
            height = self.h_pad_func(out_len)

        return width, height


    def inp_grid(self, inp, h, w, total_height, total_width, out_len):
        """
        inp is either list of numbers [[...],[...],...,[...]] or a single number [...]
        mapped to a single 2D grid
        """
        grid = np.zeros((total_height, total_width), dtype=int)
        
        if isinstance(inp[0], list): # if seq is list of lists
            for i, num in enumerate(inp):
                start_row = h + i
                grid[start_row, w+out_len-len(num):w+out_len] = [(digit + 1) for digit in num]

        
        elif isinstance(inp[0], int): # if seq is a list
            num = inp
            grid[h, w+out_len-len(num):w+out_len] = [(digit + 1) for digit in num]

        else:
            raise TypeError("Inputs are corrupted! Must be list of digits or a list containing list of digits.")
        
        return grid


    def out_grid(self, out, h, w, total_height, total_width, out_len):
        """
        out is a single number [...] mapped to a grid (used if self.out_grid = True)
        """

        grid = np.zeros((total_height, total_width), dtype=int)
        grid[total_height-h-1, w+out_len-len(out): w+out_len] = [(digit + 1) for digit in out]

        return grid



    def group_to_grid(self, group, width=None, height=None):
        """
        maps each element in the group to grid
        in a group, grid sizes are the same
        
        each group contains (inp, out) pairs
        inp can contain a single number ([...]) or multiple numbers ([[...],[...],...,[...]])
        out is always a single number ([...])

        inputs are always map to grid
        outs are only map to grid when self.out_to_gird = True, in that case out grids also share the same dimension sizes with input grids

        outs are used for training, if the loss will only calculate besd on the output numbers instead of the whole grid, they wont placed in the grid
        
        returns again a group with (inp, out) pairs, inp becomes a 2D grid and out either stays the same or also becomes 2D grid
        """

        
        out_len = len(group[0][1]) # length of the output of the first sample in the group
        w, h = self.decide_dims(out_len, width, height)

        total_height = len(group[0][0]) + 2*h + 1
        total_width = out_len + 2*w

        grid_group = []

        for (inp, out) in group:

            inp_grid = self.inp_grid(inp, h, w, total_height, total_width, out_len)

            if self.out_to_grid:
                out_grid = self.out_grid(out, h, w, total_height, total_width, out_len)
            else:
                out_grid = np.array([(digit + 1) for digit in out])
            
            grid_group.append((inp_grid, out_grid))

        return grid_group


def create_grid(name, **kwargs):
    """
    Function to create a grid 

    example: grid = create_grid(name="2d")
    
    """
    return Grid.registry[name](**kwargs)


# --------------------------------------------
# Embeddings 
# --------------------------------------------

class Embedding(ABC):
    """
    Abstract Class for defining an Embedding

    Takes a 1D/2D grid and embeds a vector for each cell 
    """

    def __init__(self, base, embed_dim=None, out_to_embed=False):
        self.base = base
        self.embed_dim = embed_dim
        self.out_to_embed = out_to_embed # if True, output is also embedded
        self.embed_dim = embed_dim

        
    registry = {}
    def __init_subclass__(cls, embed_name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if embed_name:
            Embedding.registry[embed_name] = cls


    @abstractmethod
    def embed_dict(self, num_symbols):
        pass

    @abstractmethod
    def grid_to_tensor(self, grid, *args):
        pass

    @abstractmethod
    def seq_to_tensor(self, seq, *args):
        pass

    def group_to_tensor(self, group, *args):

        embed_group = []

        for (inp, out) in group:

                inp = torch.tensor(inp)
                out = torch.tensor(out)

                inp_tensor = self.grid_to_tensor(inp, *args)

                if self.out_to_embed:
                    if inp.shape == out.shape: #both inp and out are in grid format
                        out_tensor = self.grid_to_tensor(out, *args)
                    else: #out is in list format
                        out_tensor = self.seq_to_tensor(out, *args)
                else: #out is not embedded
                    out_tensor = out

                embed_group.append((inp_tensor, out_tensor))

        return embed_group




    def all_groups_to_tensor(self, grid_groups, *args):

        embed_groups = {}
        
        for key in grid_groups.keys():

            embed_group = self.group_to_tensor(grid_groups[key], *args)
            embed_groups[key] = embed_group

        return embed_groups


class OneHot(Embedding, embed_name="one-hot"):
    """
    one-hot embedding
    each digit (including <empty>) mapped to a unique one-hot vector
    
    """

    def __init__(self, base, embed_dim=None, out_to_embed=False):
        super().__init__(base, embed_dim, out_to_embed)

        if self.embed_dim is None:
            self.embed_dim = self.base + 1

    def embed_dict(self):
        """
        defines mappings from symobls to vectors
        <empty> -> symbol 0 -> vector (1,0,0,0,...)
        digit 0 -> symbol 1 -> vector (0,1,0,0,...)
        digit 1 -> symbol 2 -> vector (0,0,1,0,...)
        
        """

        D = {}
        for i in range(0, self.base + 1):
            vec = torch.zeros(self.embed_dim)
            vec[i] = 1.0
            D[i] = vec
        return D

    def seq_to_tensor(self, seq):
        """
        maps a single number [...] to an embedded tensor of 2D
        
        """
        embed_seq = F.one_hot(seq, num_classes=self.embed_dim-1)
        zeros = torch.zeros(*embed_seq.shape[:-1], 1, dtype=embed_seq.dtype, device=embed_seq.device)
        embed_seq = torch.cat([zeros, embed_seq], dim=-1)
        embed_seq = channel_last_to_first(embed_seq)
        return embed_seq.float()

    def grid_to_tensor(self, grid):
        """
        maps a 1D/2D grid to an embedded tensor of 2D/3D
        
        """
        embed_tape = F.one_hot(grid, num_classes=self.embed_dim)
        embed_tape = channel_last_to_first(embed_tape)
        return embed_tape.float()


class OneHotEP(Embedding, embed_name="one-hot-empty-pad"):
    """
    one-hot embedding
    each digit mapped to a unique one-hot vector
    <empty> is mapped to all zeros vector
    
    """

    def __init__(self, base, embed_dim=None, out_to_embed=False):
        super().__init__(base, embed_dim, out_to_embed)

        if self.embed_dim is None:
            self.embed_dim = self.base

    def embed_dict(self):
        """
        defines mappings from symobls to vectors
        <empty> -> symbol 0 -> vector (0,0,0,0,...)
        digit 0 -> symbol 1 -> vector (1,0,0,0,...)
        digit 1 -> symbol 2 -> vector (0,1,0,0,...)
        
        """
        D = {}
        D[0] = torch.zeros(self.embed_dim)
        for i in range(1, self.base + 1):
            vec = torch.zeros(self.embed_dim)
            vec[i-1] = 1.0
            D[i] = vec
        return D
        
    def seq_to_tensor(self, seq):
        """
        maps a single number [...] to an embedded tensor of 2D
        
        """
        embed_seq = F.one_hot(seq, num_classes=self.embed_dim)
        embed_seq = channel_last_to_first(embed_seq)
        return embed_seq.float()

    def grid_to_tensor(self, grid):
        """
        maps a 1D/2D grid to an embedded tensor of 2D/3D
        
        """
        embed_tape = F.one_hot(grid, num_classes=self.embed_dim+1)
        embed_tape = channel_last_to_first(embed_tape)
        return embed_tape[1:, ...].float()





def channel_last_to_first(x: torch.Tensor):
    """
    Move the last dimension (channels) to the front.
    Works for 1D, 2D, 3D, etc.
    Example:
        [H, W, C] -> [C, H, W]
        [W, C] -> [C, W]

    """
    dims = list(range(x.ndim))
    return x.permute(dims[-1], *dims[:-1])




def create_embedding(name, **kwargs):
    """
    example: embedding = create_embedding(name="one-hot", base=2)
    
    """
    return Embedding.registry[name](**kwargs)
