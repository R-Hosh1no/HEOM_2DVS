#pragma once
#include "gpu_defines_csr.cuh"
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>
#include <eigen3/unsupported/Eigen/KroneckerProduct>
#include <cublas_v2.h>
#include <cusparse.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/complex.h>
#include "Logger.h"

template <typename R>
thrust::complex<R> toThrustComplex(const std::complex<R>& v){
    return thrust::complex<R>(v.real(), v.imag());
}


//DENSE
template <typename R, typename EigenMatType>
inline void EigentoThrustWrapper(
    const EigenMatType& DenseH,
    thrust::device_vector<thrust::complex<R>>& Matrix){
        LOG_FUNCTION_CALL();
    static_assert(
        std::is_same_v<typename EigenMatType::Scalar, std::complex<R>>,
        "Eigen matrix scalar type mismatch"
    );

    const int rows = DenseH.rows();
    const int cols = DenseH.cols();
    const int size = rows * cols;

    //
    std::vector<thrust::complex<R>> host_buffer(size);

    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            host_buffer[j * rows + i] =
                toThrustComplex<R>(DenseH(i, j));  // column-major
        }
    }

    Matrix = host_buffer;  // Host → Device
}


//SPARSE
template <typename R>
inline void EigentoThrustWrapper(
    const Eigen::SparseMatrix<std::complex<R>>& SparseH,DeviceCSR<R>& dMat){
        LOG_FUNCTION_CALL();
    using SparseMat = Eigen::SparseMatrix<std::complex<R>, Eigen::RowMajor>;

    SparseMat A = SparseH;
    A.makeCompressed();

    const int rows = A.rows();
    const int nnz  = A.nonZeros();

    std::vector<int> h_row_ptr(rows + 1);
    std::vector<int> h_col_idx(nnz);
    std::vector<thrust::complex<R>> h_values(nnz);

    // row_ptr
    for (int i = 0; i <= rows; ++i)
        h_row_ptr[i] = A.outerIndexPtr()[i];

    // col_idx & values
    for (int k = 0; k < nnz; ++k) {
        h_col_idx[k] = A.innerIndexPtr()[k];
        h_values[k]  = toThrustComplex<R>(A.valuePtr()[k]);
    }

    // Host → Device
    dMat.row_ptr = h_row_ptr;
    dMat.col_idx = h_col_idx;
    dMat.values  = h_values;
}



template <typename EigenMatType, typename R>
inline void ThrusttoEigenWrapper(
    const thrust::device_vector<thrust::complex<R>> &Matrix_gpu,
    EigenMatType &DenseH){
    LOG_FUNCTION_CALL();

    static_assert(
        std::is_same_v<typename EigenMatType::Scalar, std::complex<R>>,
        "Eigen matrix scalar type mismatch"
    );

    const int rows = DenseH.rows();
    const int cols = DenseH.cols();
    const size_t size = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    if (Matrix_gpu.size() != size) {
        throw std::runtime_error("ThrusttoEigenWrapper: size mismatch");
    }

    // Device → Host
    thrust::host_vector<thrust::complex<R>> host_buffer = Matrix_gpu;

    // Host → Eigen（column-major: j*rows + i）
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            const auto &v = host_buffer[static_cast<size_t>(j) * rows + i];
            DenseH(i, j) = std::complex<R>(v.real(), v.imag());
        }
    }
}