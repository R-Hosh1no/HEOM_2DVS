#include <pybind11/pybind11.h>
#include "main_bindings.hpp"
#include "heom_energy_rep_engine.hpp"
namespace py = pybind11;

#ifndef HEOM_ENABLE_GPU
void bind_HEOM_Energy_engine_cpu(py::module_&);


PYBIND11_MODULE(heom_module, m) {
    bind_common(m);              

    bind_HEOM_Energy_engine_cpu(m);

    m.attr("HEOM_ENABLE_GPU") = false;

}
#endif


//void bind_HEOM_Energy_engine_cpu(py::module_&);


