#pragma once
#include "Logger.h"
#include <cusparse.h>

#include "gpu_defines_csr.cuh"
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include <thrust/complex.h>
#include <type_traits>
#include <stdexcept>
#include "transporter_eigen_thrust.cuh"




template <typename R>
class HEOM_DenseGeMM {
private:
    cublasHandle_t handle = nullptr;  // non-owning
    thrust::device_vector<thrust::complex<R>> A; // row x row (column-major)
    int row = 0;

public:
    HEOM_DenseGeMM(){}
    HEOM_DenseGeMM(cublasHandle_t external_handle,
              const thrust::device_vector<thrust::complex<R>>& A_arg,
              int rowsize)
        : handle(external_handle), A(A_arg), row(rowsize)
    {
        LOG_FUNCTION_CALL();
        if (!handle) throw std::runtime_error("cublasHandle_t is null");
        if (row <= 0) throw std::runtime_error("row must be positive");
        if (A.size() != static_cast<size_t>(row) * static_cast<size_t>(row))
            throw std::runtime_error("A size mismatch (must be row*row)");
            
    }

    // output = a * A * input
    void MultAssign(const thrust::device_vector<thrust::complex<R>>& input,
                    thrust::device_vector<thrust::complex<R>>& output,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        GemmImpl(input, output, /*beta_flag=*/0,a);
    }

    // output += A * input
    void MultAdd(const thrust::device_vector<thrust::complex<R>>& input,
                 thrust::device_vector<thrust::complex<R>>& output,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        GemmImpl(input, output, /*beta_flag=*/1,a);
    }

private:
    void GemmImpl(const thrust::device_vector<thrust::complex<R>>& input,
                  thrust::device_vector<thrust::complex<R>>& output,
                  int beta_flag,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        if (input.size() % static_cast<size_t>(row) != 0)
            throw std::runtime_error("input size is not divisible by row");

        const int N = static_cast<int>(input.size() / static_cast<size_t>(row));

        if (output.size() != input.size())
            throw std::runtime_error("output size mismatch (must equal input size)");


        const thrust::complex<R> alpha=a;
        const thrust::complex<R> beta (static_cast<R>(beta_flag), 0.0);

        auto Ap = thrust::raw_pointer_cast(A.data());
        auto Bp = thrust::raw_pointer_cast(input.data());
        auto Cp = thrust::raw_pointer_cast(output.data());

        // Column-major:
        // A: (row x row), B: (row x N), C: (row x N)
        // lda=ldb=ldc=row
        if constexpr (std::is_same_v<R, float>) {
            cublasCgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        row, N, row,
                        reinterpret_cast<const cuComplex*>(&alpha),
                        reinterpret_cast<const cuComplex*>(Ap), row,
                        reinterpret_cast<const cuComplex*>(Bp), row,
                        reinterpret_cast<const cuComplex*>(&beta),
                        reinterpret_cast<cuComplex*>(Cp), row);
        } else if constexpr (std::is_same_v<R, double>) {
            cublasZgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        row, N, row,
                        reinterpret_cast<const cuDoubleComplex*>(&alpha),
                        reinterpret_cast<const cuDoubleComplex*>(Ap), row,
                        reinterpret_cast<const cuDoubleComplex*>(Bp), row,
                        reinterpret_cast<const cuDoubleComplex*>(&beta),
                        reinterpret_cast<cuDoubleComplex*>(Cp), row);
        } else {
            throw std::runtime_error("R must be float or double");
        }
    }

public:
    ~HEOM_DenseGeMM(){
        LOG_FUNCTION_CALL();
    };

    int Row() const noexcept { return row; }

    HEOM_DenseGeMM(const HEOM_DenseGeMM&) = delete;
    HEOM_DenseGeMM& operator=(const HEOM_DenseGeMM&) = delete;
    HEOM_DenseGeMM(HEOM_DenseGeMM&&) = delete;
    HEOM_DenseGeMM& operator=(HEOM_DenseGeMM&&) = delete;
};




template <typename R>
class HEOM_SparseSpMM {
private:
    cusparseHandle_t handle = nullptr; // non-owning
    int row = 0;
    int N = 0;
    int nnz = 0;

    DeviceCSR<R> A;                    // row×row
    mutable  cusparseSpMatDescr_t matA = nullptr;

    mutable cusparseDnMatDescr_t matB = nullptr; // row×N
    mutable cusparseDnMatDescr_t matC = nullptr; // row×N

    cudaDataType valueType;

    mutable size_t bufferSize = 0;
    mutable thrust::device_vector<char> workspace;

    mutable const void* lastB = nullptr;
    mutable void*       lastC = nullptr;

public:
    HEOM_SparseSpMM(){}
    HEOM_SparseSpMM(cusparseHandle_t external_handle,
                      const DeviceCSR<R>& A_csr,
                      int rowsize,
                      int N_fixed)
        : handle(external_handle), row(rowsize), N(N_fixed), A(A_csr)
    {
        LOG_FUNCTION_CALL();
        if (!handle) throw std::runtime_error("cusparseHandle_t is null");
        if (row <= 0 || N <= 0) throw std::runtime_error("row/N must be positive");
        if (A.row_ptr.size() != static_cast<size_t>(row + 1))
            throw std::runtime_error("A.row_ptr size mismatch");
        nnz = static_cast<int>(A.values.size());
        if (A.col_idx.size() != static_cast<size_t>(nnz))
            throw std::runtime_error("A.col_idx size mismatch");

        if constexpr (std::is_same_v<R, float>) valueType = CUDA_C_32F;
        else if constexpr (std::is_same_v<R, double>) valueType = CUDA_C_64F;
        else throw std::runtime_error("R must be float or double");

        // --- Create matA (CSR) once ---
        void* dRowPtr = (void*)thrust::raw_pointer_cast(A.row_ptr.data());
        void* dColInd = (void*)thrust::raw_pointer_cast(A.col_idx.data());
        void* dValues = (void*)thrust::raw_pointer_cast(A.values.data());


            cusparseCreateCsr(&matA,
                              row, row, nnz,
                              dRowPtr, dColInd, dValues,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                              CUSPARSE_INDEX_BASE_ZERO,
                              valueType);

        // --- Create matB/matC once (pointer is dummy for now) ---
        // ld = row, column-major

            cusparseCreateDnMat(&matB, row, N, row,
                                /*values=*/nullptr, valueType, CUSPARSE_ORDER_COL);

            cusparseCreateDnMat(&matC, row, N, row,
                                /*values=*/nullptr, valueType, CUSPARSE_ORDER_COL);

    }

    // output = a * A * input
    void MultAssign(const thrust::device_vector<thrust::complex<R>>& input,
                    thrust::device_vector<thrust::complex<R>>& output,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        SpmmImpl(input, output, /*beta_flag=*/0,a);
    }

    // output += A * input
    void MultAdd(const thrust::device_vector<thrust::complex<R>>& input,
                 thrust::device_vector<thrust::complex<R>>& output,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        SpmmImpl(input, output, /*beta_flag=*/1,a);
    }

private:
    void EnsureWorkspace(const void* dB, void* dC) const{
        LOG_FUNCTION_CALL();
        cusparseDnMatSetValues(matB, const_cast<void*>(dB));
        cusparseDnMatSetValues(matC, dC);

        if (bufferSize == 0) {
            thrust::complex<R> alpha(1.0, 0.0);
            thrust::complex<R> beta(0.0, 0.0);


                cusparseSpMM_bufferSize(handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        (const void*)&alpha,
                                        matA, matB,
                                        (const void*)&beta,
                                        matC,
                                        valueType,
                                        CUSPARSE_SPMM_ALG_DEFAULT,
                                        &bufferSize);
            workspace.resize(bufferSize);
        }
    }

    void SpmmImpl(const thrust::device_vector<thrust::complex<R>>& input,
                  thrust::device_vector<thrust::complex<R>>& output,
                  int beta_flag,const thrust::complex<R> a)const
    {
        LOG_FUNCTION_CALL();
        const size_t expected = static_cast<size_t>(row) * static_cast<size_t>(N);
        if (input.size() != expected)  throw std::runtime_error("input size mismatch (row*N)");
        if (output.size() != expected) throw std::runtime_error("output size mismatch (row*N)");

        const void* dB = (const void*)thrust::raw_pointer_cast(input.data());
        void*       dC = (void*)thrust::raw_pointer_cast(output.data());

        if (bufferSize == 0) {
            EnsureWorkspace(dB, dC);
            lastB = dB; lastC = dC;
        } else {
            if (dB != lastB) {
                cusparseDnMatSetValues(matB, const_cast<void*>(dB));
                lastB = dB;
            }
            if (dC != lastC) {
                cusparseDnMatSetValues(matC, dC);
                lastC = dC;
            }
        }

        thrust::complex<R> alpha=a;
        thrust::complex<R>   beta(static_cast<R>(beta_flag), 0.0);

        void* dBuffer = (void*)thrust::raw_pointer_cast(workspace.data());

        
            cusparseSpMM(handle,
                         CUSPARSE_OPERATION_NON_TRANSPOSE,
                         CUSPARSE_OPERATION_NON_TRANSPOSE,
                         (const void*)&alpha,
                         matA, matB,
                         (const void*)&beta,
                         matC,
                         valueType,
                         CUSPARSE_SPMM_ALG_DEFAULT,
                         dBuffer);
    }

public:
    ~HEOM_SparseSpMM() {
        LOG_FUNCTION_CALL();
        if (matA) cusparseDestroySpMat(matA);
        if (matB) cusparseDestroyDnMat(matB);
        if (matC) cusparseDestroyDnMat(matC);
    }

    HEOM_SparseSpMM(const HEOM_SparseSpMM&) = delete;
    HEOM_SparseSpMM& operator=(const HEOM_SparseSpMM&) = delete;
    HEOM_SparseSpMM(HEOM_SparseSpMM&&) = delete;
    HEOM_SparseSpMM& operator=(HEOM_SparseSpMM&&) = delete;
};