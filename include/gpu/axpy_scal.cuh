#pragma once
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/complex.h>

template <typename R>
inline void Axpy_gpu(
    cublasHandle_t handle,
    thrust::device_vector<thrust::complex<R>>& y,
    const thrust::device_vector<thrust::complex<R>>& x,
    R alpha ) {
    const int n = static_cast<int>(y.size());
    if (n == 0) return;

    auto* dy = reinterpret_cast<cuComplex*>(
        thrust::raw_pointer_cast(y.data())
    );
    const auto* dx = reinterpret_cast<const cuComplex*>(
        thrust::raw_pointer_cast(x.data())
    );

    if constexpr (std::is_same_v<R, float>) {
        cuComplex a{alpha, 0.0f};
        cublasCaxpy(handle, n, &a, dx, 1, dy, 1);
    }
    else if constexpr (std::is_same_v<R, double>) {
        cuDoubleComplex a{alpha, 0.0};
        cublasZaxpy(
            handle,
            n,
            &a,
            reinterpret_cast<const cuDoubleComplex*>(dx),
            1,
            reinterpret_cast<cuDoubleComplex*>(dy),
            1
        );
    }
}

template <typename R>
inline void Axpy_gpu(
    cublasHandle_t handle,
    thrust::device_vector<thrust::complex<R>>& y,
    const thrust::device_vector<thrust::complex<R>>& x,
    thrust::complex<R> alpha) {
    const int n = static_cast<int>(y.size());
    if (n == 0) return;

    auto* dy = reinterpret_cast<cuComplex*>(
        thrust::raw_pointer_cast(y.data())
    );
    const auto* dx = reinterpret_cast<const cuComplex*>(
        thrust::raw_pointer_cast(x.data())
    );

    if constexpr (std::is_same_v<R, float>) {
        cuComplex a{alpha.real(), alpha.imag()};
        cublasCaxpy(handle, n, &a, dx, 1, dy, 1);
    }
    else if constexpr (std::is_same_v<R, double>) {
        cuDoubleComplex a{alpha.real(), alpha.imag()};
        cublasZaxpy(
            handle,
            n,
            &a,
            reinterpret_cast<const cuDoubleComplex*>(dx),
            1,
            reinterpret_cast<cuDoubleComplex*>(dy),
            1
        );
    }
}


template <typename R>
inline void Scal_gpu(
    cublasHandle_t handle,
    thrust::device_vector<thrust::complex<R>>& x,
    R alpha   
) {
    const int n = static_cast<int>(x.size());
    if (n == 0) return;

    auto* dx = reinterpret_cast<cuComplex*>(
        thrust::raw_pointer_cast(x.data())
    );

    if constexpr (std::is_same_v<R, float>) {
        cuComplex a{alpha, 0.0f};
        cublasCscal(handle, n, &a, dx, 1);
    }
    else if constexpr (std::is_same_v<R, double>) {
        cuDoubleComplex a{alpha, 0.0};
        cublasZscal(
            handle,
            n,
            &a,
            reinterpret_cast<cuDoubleComplex*>(dx),
            1
        );
    }
}

template <typename R>
inline void Scal_gpu(
    cublasHandle_t handle,
    thrust::device_vector<thrust::complex<R>>& x,
    thrust::complex<R> alpha
) {
    const int n = static_cast<int>(x.size());
    if (n == 0) return;

    auto* dx = reinterpret_cast<cuComplex*>(
        thrust::raw_pointer_cast(x.data())
    );

    if constexpr (std::is_same_v<R, float>) {
        cuComplex a{alpha.real(), alpha.imag()};
        cublasCscal(handle, n, &a, dx, 1);
    }
    else if constexpr (std::is_same_v<R, double>) {
        cuDoubleComplex a{alpha.real(), alpha.imag()};
        cublasZscal(
            handle,
            n,
            &a,
            reinterpret_cast<cuDoubleComplex*>(dx),
            1
        );
    }
}
