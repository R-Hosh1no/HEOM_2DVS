import numpy as np
from .. import heom_module

def Create_Matrix_Group(MatHs: np.ndarray | list[np.ndarray]) -> heom_module.OperatorWrapper:

    if isinstance(MatHs, np.ndarray):
        mat_objs = [heom_module.Matrix_pythonbinded(MatHs)]
    elif isinstance(MatHs, (list, tuple)):
        mat_objs = [heom_module.Matrix_pythonbinded(np.asarray(m, dtype=np.complex128)) for m in MatHs]
    else:
        raise TypeError("MatHs must be a 2D numpy array or list of 2D arrays")
    hw = heom_module.OperatorWrapper(mat_objs)
    return hw