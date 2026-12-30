from fractions import Fraction
import numpy as np
from scipy.optimize import linear_sum_assignment
def exact(b):
    matrix=np.asarray(b['confusion'],dtype=np.int64)
    i,j=linear_sum_assignment(-matrix)
    t=matrix[i,j]
    denom=matrix.sum(1)[i]+matrix.sum(0)[j]-t
    terms=[Fraction(100*int(u),int(v)) for u,v in zip(t,denom) if v>0]
    return sum(terms)/len(terms)
