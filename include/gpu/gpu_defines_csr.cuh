#pragma once
#include <thrust/device_vector.h>
#include <thrust/complex.h>

template <typename R>
struct DeviceCSR {
    thrust::device_vector<int> row_ptr;
    thrust::device_vector<int> col_idx;
    thrust::device_vector<thrust::complex<R>> values;
};