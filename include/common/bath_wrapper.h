#pragma once
#include <pybind11/stl.h>
#include <pybind11/pybind11.h>
#include "Logger.h"
#include "matrix_wrapper.hpp"
#include "hamiltonian_wrapper.h"
#include <memory>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

struct BathWrapper {
    std::vector<std::shared_ptr<OperatorWrapper>> MatV;
    int max_level_bath=2100000000;//default infinite
    std::complex<double> Phi = 0.0;
    std::complex<double> Theta_r0 = 0.0;
    std::vector<std::complex<double>> Theta_cn;
    std::complex<double> Gzi_xx = 0.0;
    std::vector<std::complex<double>> nu;

    

    BathWrapper() = default;

    BathWrapper(
                const std::vector<std::shared_ptr<OperatorWrapper>>& MatV_arg,
                int max_level_bath_arg,
                std::complex<double> Phi_arg,
                std::complex<double> Theta_r0_arg,
                const std::vector<std::complex<double>>& Theta_cn_arg,
                std::complex<double> Gzi_xx_arg,
                const std::vector<std::complex<double>>& nu_arg)
        :
          MatV(MatV_arg),
          max_level_bath(max_level_bath_arg),
          Phi(Phi_arg),
          Theta_r0(Theta_r0_arg),
          Theta_cn(Theta_cn_arg),
          Gzi_xx(Gzi_xx_arg),
          nu(nu_arg)
    {}
};


inline void bind_BathWrapper(py::module_ &m){
    py::class_<BathWrapper,std::shared_ptr<BathWrapper>>(m, "BathWrapper")
        .def(py::init<>())
        .def(py::init<const std::vector<std::shared_ptr<OperatorWrapper>>&,int, std::complex<double>, std::complex<double>,
                      const std::vector<std::complex<double>>&, std::complex<double>,
                      const std::vector<std::complex<double>>&>(),
             py::arg("MatV"),
             py::arg("max_level_bath"),
             py::arg("Phi"),
             py::arg("Theta_r0"),
             py::arg("Theta_cn"),
             py::arg("Gzi_xx"),
             py::arg("nu"))
        .def_readwrite("MatV", &BathWrapper::MatV)
        .def_readwrite("max_level_bath", &BathWrapper::max_level_bath)
        .def_readwrite("Phi", &BathWrapper::Phi)
        .def_readwrite("Theta_r0", &BathWrapper::Theta_r0)
        .def_readwrite("Theta_cn", &BathWrapper::Theta_cn)
        .def_readwrite("Gzi_xx", &BathWrapper::Gzi_xx)
        .def_readwrite("nu", &BathWrapper::nu);
}