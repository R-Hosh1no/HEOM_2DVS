#pragma once
#include <pybind11/stl.h>
#include <pybind11/pybind11.h>
#include "Logger.h"
#include "matrix_wrapper.hpp"
#include "enum_defines.hpp"
#include <memory>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;



struct OperatorWrapper {
    std::vector<Matrix_pythonbinded> MatHs;
    Opr_Type OprType; 

    OperatorWrapper() = default;

    OperatorWrapper(const std::vector<Matrix_pythonbinded>& MatHs_arg,Opr_Type Operatortype_arg)
        :MatHs(MatHs_arg),OprType(Operatortype_arg)
    {}


    // Definition operators
    OperatorWrapper operator*(double scalar) const {
    OperatorWrapper result = *this;
    if (!result.MatHs.empty()) {
        for (auto& val : result.MatHs[0].Mat) {
            val *= scalar;
        }
    }
    return result;
    }


    OperatorWrapper& operator*=(double scalar) {
    if (!MatHs.empty()) {
        for (auto& val : MatHs[0].Mat) {
            val *= scalar;
        }
    }
    return *this;
    }


};

inline void bind_OperatorWrapper(py::module_ &m){
    py::class_<OperatorWrapper, std::shared_ptr<OperatorWrapper>>(m, "OperatorWrapper")
        .def(py::init<>()) 


        .def(py::init<
                const std::vector<Matrix_pythonbinded>&,
                Opr_Type
            >(),
            py::arg("MatHs"),
            py::arg("OprType") = Opr_Type::Unitary   
        )


        .def_readwrite("MatHs", &OperatorWrapper::MatHs)
        .def_readwrite("OprType", &OperatorWrapper::OprType)

        .def("__mul__",  [](const OperatorWrapper& self, double s) { return self * s; })
        .def("__rmul__", [](const OperatorWrapper& self, double s) { return self * s; })
        .def("__imul__", [](OperatorWrapper& self, double s) -> OperatorWrapper& { return self *= s; })
    ;
}


void bind_HEOM_Energy_engine_cpu(py::module_& m);