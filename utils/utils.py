import numpy as np

# --------------------------------------------
# Parameter Functions
# --------------------------------------------

REGISTRY = {}

def register(name):
    def decorator(fn):
        REGISTRY[name] = fn
        return fn
    return decorator

@register("linear")
def linear_param(n, scale=1, offset=0):
    return n*scale + offset

@register("log")
def log_param(n, base=None):
    
    if n < 2:
        return 1
    if base == None:
        return int(np.ceil(np.log(n)))
    
    else:
        return int(np.ceil(np.log(n)/np.log(base)))

@register("power")
def power_param(n, power=1, offset=0):
    return int(n**power) + offset

def create_function(name, **kwargs):
    """
    example:
        func = create_function("linear", weight=2, bias=0)
        print(func(10)) -> 20

    """
    fn = REGISTRY[name]
    return lambda n: fn(n, **kwargs)


# --------------------------------------------
# List-base10 conversion
# --------------------------------------------

def digits_to_int(num_as_digits, base):
    """
    convert digit list to base 10 int
        
    input  : [a_(n-1), ... , a_(0)]
    output : a_(n-1)*base^(n-1) + a_(n-2)*base^(n-2) + ... + a_1*base^1 + a_0*base^0  

    """
    num = 0
    for i, digit in enumerate(num_as_digits):
        num = (num * base) + digit

    return num


def int_to_digits(num, base):
    """
    convert base 10 int to digit list
        
    input  : a_(n-1)*base^(n-1) + a_(n-2)*base^(n-2) + ... + a_1*base^1 + a_0*base^0 
    output : [a_(n-1), ... , a_0]
        
    """

    if num == 0:
        return [0]

    digits = []
    while num:
        num, r = divmod(num, base)
        digits.append(r)

    return digits[::-1] 