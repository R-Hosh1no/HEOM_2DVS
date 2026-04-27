/*#include <pybind11/pybind11.h>
#include "main_bindings.hpp"

namespace py = pybind11;

void bind_HEOM_Energy_engine_cpu(py::module_&);
#ifdef HEOM_ENABLE_GPU
void bind_HEOM_Energy_engine_gpu(py::module_&);
#endif

PYBIND11_MODULE(heom_module, m) {
    bind_common(m);              

    bind_HEOM_Energy_engine_cpu(m);

#ifdef HEOM_ENABLE_GPU
    bind_HEOM_Energy_engine_gpu(m);
#else
     m.attr("HEOM_ENABLE_GPU") = false;
#endif
}*/