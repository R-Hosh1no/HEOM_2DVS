
def _try_preload_cuda_deps():
    import os, ctypes

    try:
        from importlib import resources
    except Exception:
        return  # old python (not your case)

    # (package, soname) list
    targets = [
        ("nvidia.cuda_runtime", "libcudart.so.12"),
        ("nvidia.cublas",       "libcublas.so.12"),
        ("nvidia.cublas",       "libcublasLt.so.12"),
        ("nvidia.cusparse",     "libcusparse.so.12"),
        # sometimes needed by cusparse/cublas on newer stacks
        ("nvidia.nvjitlink",    "libnvJitLink.so.12"),
    ]

    for pkg_name, so in targets:
        try:
            libdir = resources.files(pkg_name) / "lib"
            path = libdir / so
            if path.is_file():
                ctypes.CDLL(os.fspath(path), mode=ctypes.RTLD_GLOBAL)
        except ModuleNotFoundError:
            # package not installed -> ignore
            pass
        except FileNotFoundError:
            pass
        except OSError:
            # missing deps, wrong GLIBC, etc. -> ignore here; real import may still fail
            pass

_try_preload_cuda_deps()

from . import heom_module
from .heom_module import HEOM_Energy_engine_cpu
__all__ = ["HEOM_Energy_engine_cpu"]

if heom_module.HEOM_ENABLE_GPU:
    from .heom_module import HEOM_Energy_engine_gpu
    __all__ += ["HEOM_Energy_engine_gpu"]

from .pythonfiles.set_matrix_group import Create_Matrix_Group
__all__ += ["Create_Matrix_Group"]

from .pythonfiles.set_engine_params import create_system_parameter
__all__ += ["create_system_parameter"]

from .pythonfiles.set_bath import create_ado_creating_type
from .pythonfiles.set_bath import create_bath_Drude
from .pythonfiles.set_bath import create_bath_Drude_Pade
__all__ += ["create_ado_creating_type","create_bath_Drude","create_bath_Drude_Pade"]

from .pythonfiles.set_Interaction_profiles import create_1D_profile
from .pythonfiles.set_Interaction_profiles import create_2D_profile
from .pythonfiles.set_Interaction_profiles import create_3D_Slice_profile
__all__ += ["create_1D_profile","create_2D_profile","create_3D_Slice_profile"]

from .pythonfiles.eigensolver import Make_Hamiltonian_Eigenvector_LHMM
__all__ += ["Make_Hamiltonian_Eigenvector_LHMM"]

from .pythonfiles.spectrum_output import export_time_domain_1D
from .pythonfiles.spectrum_output import export_freq_domain_1D
from .pythonfiles.spectrum_output import export_time_domain_2D
from .pythonfiles.spectrum_output import export_freq_domain_2D
from .pythonfiles.spectrum_output import export_time_domain_3D_slice
from .pythonfiles.spectrum_output import export_freq_domain_3D_slice
__all__ += ["export_time_domain_1D","export_freq_domain_1D","export_time_domain_2D","export_freq_domain_2D","export_time_domain_3D_slice","export_freq_domain_3D_slice"]
