#pragma once
#include "defines_heom_engine.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <complex>
#include <memory>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>

namespace py = pybind11;


//
class Matrix_pythonbinded {
public:
    int rows = -1;
    int cols = -1;
    std::vector<std::complex<double>> Mat;

    Matrix_pythonbinded(py::array_t<std::complex<double>,
        py::array::c_style | py::array::forcecast> arr) 
    {
        auto buf = arr.request();
        if (buf.ndim != 2)
            throw std::runtime_error("Expected a 2D numpy array");

        rows = static_cast<int>(buf.shape[0]);
        cols = static_cast<int>(buf.shape[1]);

        auto ptr = static_cast<std::complex<double>*>(buf.ptr);
        Mat.assign(ptr, ptr + rows * cols);
    }

    Matrix_pythonbinded() = default; 
};


inline void bind_Matrix_pythonbinded(py::module_ &m) {
    py::class_<Matrix_pythonbinded,std::shared_ptr<Matrix_pythonbinded>>(m, "Matrix_pythonbinded")
        .def(py::init<>())
        .def(py::init<py::array_t<std::complex<double>,
              py::array::c_style | py::array::forcecast>>())
        .def_readwrite("rows", &Matrix_pythonbinded::rows)
        .def_readwrite("cols", &Matrix_pythonbinded::cols)
        .def_readwrite("Mat", &Matrix_pythonbinded::Mat);
}


template <typename EigenMatType>
class Eigen_Dense {
public:
    EigenMatType DenseMat;

    Eigen_Dense(){};

    inline explicit Eigen_Dense(const Matrix_pythonbinded& m) {
        DenseMat.resize(m.rows, m.cols);
        for (int i = 0; i < m.rows; ++i)
            for (int j = 0; j < m.cols; ++j)
                DenseMat(i, j) = m.Mat[i * m.cols + j];
    }

    inline explicit Eigen_Dense(const std::shared_ptr<Matrix_pythonbinded>& m) {
        DenseMat.resize(m->rows, m->cols);
        for (int i = 0; i < m->rows; ++i)
            for (int j = 0; j < m->cols; ++j)
                DenseMat(i, j) = m->Mat[i * m->cols + j];
    }
};

