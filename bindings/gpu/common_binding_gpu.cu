#include <pybind11/pybind11.h>
#include "main_bindings.hpp"
#include "heom_energy_rep_engine_gpu.cuh"
#include "heom_energy_rep_engine.hpp"

namespace py = pybind11;


#ifdef HEOM_ENABLE_GPU
void bind_HEOM_Energy_engine_cpu(py::module_&);
void bind_HEOM_Energy_engine_gpu(py::module_&);

PYBIND11_MODULE(heom_module, m) {
    bind_common(m);              

    bind_HEOM_Energy_engine_cpu(m);
    bind_HEOM_Energy_engine_gpu(m);

    m.attr("HEOM_ENABLE_GPU") = true;

}
#endif





//void bind_HEOM_Energy_engine_gpu(py::module_&);

/*
main_bindings.cpp

#include <pybind11/stl.h>
#include <pybind11/pybind11.h>
#include "defines_heom_engine.hpp"    
#include "matrix_wrapper.hpp"
#include "hamiltonian_wrapper.h"
#include "bath_wrapper.h"
#include "defines_pulse.hpp"
#include "main_bindings.hpp"

namespace py = pybind11;

void bind_Operator_format(py::module_&);
void bind_Matrix_Format(py::module_&);
void bind_Precision_Format(py::module_&);
void bind_Timedev_Type(py::module_&);
void bind_ADO_Construction_Type(py::module_& );
void bind_Matrix_pythonbinded(py::module_&);
void bind_BathWrapper(py::module_&);
void bind_OperatorWrapper(py::module_&);
void bind_Heom_engine_params(py::module_&);
void bind_Heom_bath_params(py::module_& );
void bind_Equilibration_params(py::module_&);
void bind_Pulse_Type(py::module_&);
void bind_Pulse_Info(py::module_&);
void bind_One_D_params(py::module_&);
void bind_Two_D_params(py::module_&);
void bind_Three_D_Slice_params(py::module_&);

void bind_common(py::module_ &m) {
    bind_Operator_format(m);
    bind_Matrix_Format(m);
    bind_Precision_Format(m);
    bind_Timedev_Type(m);
    bind_ADO_Construction_Type(m);
    bind_Matrix_pythonbinded(m);
    bind_BathWrapper(m);
    bind_OperatorWrapper(m);
    bind_Heom_engine_params(m);
    bind_Heom_bath_params(m);
    bind_Equilibration_params(m);

    bind_Pulse_Type(m);
    bind_Pulse_Info(m);
    bind_One_D_params(m);
    bind_Two_D_params(m);
    bind_Three_D_Slice_params(m);
}
main_bindings.hpp

#pragma once
#include <pybind11/pybind11.h>
namespace py = pybind11;
void bind_common(py::module_ &m);

common_binding_cpu.cpp
#include <pybind11/pybind11.h>
#include "main_bindings.hpp"
#include "heom_energy_rep_engine.hpp"
namespace py = pybind11;


void bind_HEOM_Energy_engine_cpu(py::module_&);


PYBIND11_MODULE(heom_module, m) {
    bind_common(m);              

    bind_HEOM_Energy_engine_cpu(m);



}

*/