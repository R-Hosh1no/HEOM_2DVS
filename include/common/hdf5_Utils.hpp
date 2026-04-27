#pragma once
#include "Logger.h"
#include <H5Cpp.h>
#include <eigen3/Eigen/Dense>
#include <string>
#include <complex>
#include <vector>
#include <filesystem>
#include <stdexcept>
#include <cstring>

namespace fs = std::filesystem;


template <typename EigenMatType>
inline void save_to_Equilibration_hdf5(const EigenMatType& matrix, const std::string& output_dir) {
    LOG_FUNCTION_CALL();
    static_assert(
        std::is_same<EigenMatType, Eigen::MatrixXcf>::value ||
        std::is_same<EigenMatType, Eigen::MatrixXcd>::value,
        "EigenMatType must be Eigen::MatrixXcf or MatrixXcd"
    );

    fs::create_directories(output_dir);
    std::string file_path = output_dir + "/Equilibration.h5";

    using ComplexDouble = std::complex<double>;
    Eigen::Matrix<ComplexDouble, Eigen::Dynamic, Eigen::Dynamic> mat_double =
        matrix.template cast<ComplexDouble>();

    H5::H5File file(file_path, H5F_ACC_TRUNC);


    H5::CompType complexType(sizeof(ComplexDouble));
    complexType.insertMember("real", 0, H5::PredType::NATIVE_DOUBLE);
    complexType.insertMember("imag", sizeof(double), H5::PredType::NATIVE_DOUBLE);


    hsize_t dims[2] = { (hsize_t)mat_double.rows(), (hsize_t)mat_double.cols() };
    H5::DataSpace dataspace(2, dims);


    H5::DataSet dataset = file.createDataSet("dataset", complexType, dataspace);
    dataset.write(mat_double.data(), complexType);
}



template <typename EigenMatType, typename R>
inline EigenMatType load_from_Equilibration_hdf5(const std::string& input_dir) {
    LOG_FUNCTION_CALL();
    using ComplexDouble = std::complex<double>;

    std::string file_path = input_dir + "/Equilibration.h5";

    H5::H5File file(file_path, H5F_ACC_RDONLY);

    H5::DataSet dataset = file.openDataSet("dataset");
    H5::DataSpace dataspace = dataset.getSpace();

    hsize_t dims[2];
    dataspace.getSimpleExtentDims(dims);

    std::vector<ComplexDouble> buffer(dims[0] * dims[1]);


    H5::CompType complexType(sizeof(ComplexDouble));
    complexType.insertMember("real", 0, H5::PredType::NATIVE_DOUBLE);
    complexType.insertMember("imag", sizeof(double), H5::PredType::NATIVE_DOUBLE);

    dataset.read(buffer.data(), complexType);


    Eigen::Matrix<ComplexDouble, Eigen::Dynamic, Eigen::Dynamic> mat_double(dims[0], dims[1]);
    std::memcpy(mat_double.data(), buffer.data(), buffer.size() * sizeof(ComplexDouble));

    return mat_double.template cast<std::complex<R>>();
}



inline void save_R_1D_with_time_to_hdf5(const std::vector<std::complex<double>>& R,
                                 double dt,
                                 int stepdur,
                                 const std::string& output_dir)
{
    LOG_FUNCTION_CALL();
    fs::create_directories(output_dir);
    std::string file_path = output_dir + "/1D_Time_Domain.h5";

    H5::H5File file(file_path, H5F_ACC_TRUNC);

    using ComplexDouble = std::complex<double>;

    // HDF5に複素数型を定義（real + imag）
    H5::CompType complexType(sizeof(ComplexDouble));
    complexType.insertMember("real", 0, H5::PredType::NATIVE_DOUBLE);
    complexType.insertMember("imag", sizeof(double), H5::PredType::NATIVE_DOUBLE);

    hsize_t dims_R[1] = { (hsize_t)R.size() };
    H5::DataSpace space_R(1, dims_R);
    H5::DataSet dataset_R = file.createDataSet("R", complexType, space_R);
    dataset_R.write(R.data(), complexType);


    double interval = dt * stepdur;
    std::vector<double> t(R.size());
    for (size_t i = 0; i < R.size(); ++i)
        t[i] = i * interval;

    hsize_t dims_t[1] = { (hsize_t)t.size() };
    H5::DataSpace space_t(1, dims_t);
    H5::DataSet dataset_t = file.createDataSet("t", H5::PredType::NATIVE_DOUBLE, space_t);
    dataset_t.write(t.data(), H5::PredType::NATIVE_DOUBLE);


    auto write_attr = [&](const std::string& name, auto value) {
        H5::DataSpace attr_space(H5S_SCALAR);
        auto attr = file.createAttribute(name, H5::PredType::NATIVE_DOUBLE, attr_space);
        attr.write(H5::PredType::NATIVE_DOUBLE, &value);
    };

    write_attr("dt", dt);
    write_attr("stepdur", static_cast<double>(stepdur));
    write_attr("interval", interval);
}



///////////////2D/////////////////////
inline void save_R_2D_with_time_to_hdf5(
    const std::vector<std::vector<std::complex<double>>>& R2,
    double dt,
    int stepdur1,
    int stepdur2,
    const std::string& output_dir)
{
    LOG_FUNCTION_CALL();
    namespace fs = std::filesystem;
    fs::create_directories(output_dir);

    std::string file_path = output_dir + "/2D_Time_Domain.h5";
    H5::H5File file(file_path, H5F_ACC_TRUNC);

    using ComplexDouble = std::complex<double>;

    // ---- HDF5 Complex Type ----
    H5::CompType complexType(sizeof(ComplexDouble));
    complexType.insertMember("real", 0, H5::PredType::NATIVE_DOUBLE);
    complexType.insertMember("imag", sizeof(double), H5::PredType::NATIVE_DOUBLE);

    size_t T1 = R2.size();
    size_t T3 = R2[0].size();

    // ---- Dataset R2 (T1 x T3) ----
    hsize_t dims_R[2] = { (hsize_t)T1, (hsize_t)T3 };
    H5::DataSpace space_R(2, dims_R);
    H5::DataSet dataset_R = file.createDataSet("R", complexType, space_R);

    // flatten for writing
    std::vector<ComplexDouble> R_flat(T1 * T3);
    for (size_t i = 0; i < T1; ++i)
        for (size_t j = 0; j < T3; ++j)
            R_flat[i*T3 + j] = R2[i][j];

    dataset_R.write(R_flat.data(), complexType);

    // ---- time axes ----
    double interval1 = dt * stepdur1;
    double interval2 = dt * stepdur2;

    std::vector<double> t1(T1), t3(T3);
    for (size_t i = 0; i < T1; ++i) t1[i] = i * interval1;
    for (size_t j = 0; j < T3; ++j) t3[j] = j * interval2;

    // write t1 axis
    hsize_t dims_t1[1] = { (hsize_t)T1 };
    H5::DataSpace space_t1(1, dims_t1);
    file.createDataSet("t1", H5::PredType::NATIVE_DOUBLE, space_t1)
        .write(t1.data(), H5::PredType::NATIVE_DOUBLE);

    // write t3 axis
    hsize_t dims_t3[1] = { (hsize_t)T3 };
    H5::DataSpace space_t3(1, dims_t3);
    file.createDataSet("t3", H5::PredType::NATIVE_DOUBLE, space_t3)
        .write(t3.data(), H5::PredType::NATIVE_DOUBLE);

    // ---- metadata ----
    auto write_attr = [&](const std::string& name, double value) {
        H5::DataSpace attr_space(H5S_SCALAR);
        auto attr = file.createAttribute(name, H5::PredType::NATIVE_DOUBLE, attr_space);
        attr.write(H5::PredType::NATIVE_DOUBLE, &value);
    };

    write_attr("dt", dt);
    write_attr("stepdur1", (double)stepdur1);
    write_attr("interval1", interval1);
    write_attr("stepdur2", (double)stepdur2);
    write_attr("interval2", interval2);
}

///////////////3D/////////////////////

struct TimeInfo {
    double value;         // 小数を含む数値で保持
    int unit_idx;         // 単位インデックス
    std::string unit;     // "us" など
};

// ---------------------------------------------
// 秒 → 最適単位へ変換（共通処理）
// ---------------------------------------------
inline TimeInfo convertTime(double sec){
    LOG_FUNCTION_CALL();
    const double scale[] = {
        1.0,               // 0:s
        1e3,               // 1:ms
        1e6,               // 2:us
        1e9,               // 3:ns
        1e12,              // 4:ps
        1e15,              // 5:fs
        1e18,              // 6:as
        1e21               // 7:zs
    };

    const char* unit_str[] = {"s","ms","us","ns","ps","fs","as","zs"};

    double converted = 0.0;
    int unit = 0;

    for (int i = 0; i < 8; i++) {
        double v = sec * scale[i];
        if (v >= 1.0) {
            converted = v;   // ← double のまま
            unit = i;
            break;
        }
    }

    return TimeInfo{converted, unit, unit_str[unit]};
}


inline std::string MakeFileName_3D_slice(const TimeInfo& t){
    LOG_FUNCTION_CALL();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "/3D_Slice_t2_%0.6f_%s.h5",   // %.6f 小数6桁
                  t.value,
                  t.unit.c_str());

    return std::string(buf);
}


inline void save_R_3D_slice_with_time_to_hdf5(
    const std::vector<std::vector<std::complex<double>>>& R2,
    double dt,
    int stepdur1,
    int stepdur2,
    const std::string& output_dir,
    double WaitTime_sec){
    LOG_FUNCTION_CALL();
    namespace fs = std::filesystem;
    fs::create_directories(output_dir);

    // ---- 共通変換 ----
    TimeInfo tinfo = convertTime(WaitTime_sec);

    // ---- ファイル名にも利用 ----
    std::string fname = MakeFileName_3D_slice(tinfo);
    std::string file_path = output_dir + fname;
    H5::H5File file(file_path, H5F_ACC_TRUNC);

    using ComplexDouble = std::complex<double>;

    // ---- 複素数 HDF5 type ----
    H5::CompType complexType(sizeof(ComplexDouble));
    complexType.insertMember("real", 0, H5::PredType::NATIVE_DOUBLE);
    complexType.insertMember("imag", sizeof(double), H5::PredType::NATIVE_DOUBLE);

    size_t T1 = R2.size();
    size_t T3 = R2[0].size();

    // ---- R2 ----
    hsize_t dims_R[2] = { (hsize_t)T1, (hsize_t)T3 };
    H5::DataSpace space_R(2, dims_R);
    H5::DataSet dataset_R = file.createDataSet("R", complexType, space_R);

    std::vector<ComplexDouble> R_flat(T1 * T3);
    for (size_t i = 0; i < T1; ++i)
        for (size_t j = 0; j < T3; ++j)
            R_flat[i*T3 + j] = R2[i][j];

    dataset_R.write(R_flat.data(), complexType);

    // ---- axes ----
    double interval1 = dt * stepdur1;
    double interval2 = dt * stepdur2;
    std::vector<double> t1(T1), t3(T3);
    for (size_t i = 0; i < T1; ++i) t1[i] = i * interval1;
    for (size_t j = 0; j < T3; ++j) t3[j] = j * interval2;

    hsize_t dims_t1[1] = { (hsize_t)T1 };
    file.createDataSet("t1", H5::PredType::NATIVE_DOUBLE, H5::DataSpace(1, dims_t1))
        .write(t1.data(), H5::PredType::NATIVE_DOUBLE);

    hsize_t dims_t3[1] = { (hsize_t)T3 };
    file.createDataSet("t3", H5::PredType::NATIVE_DOUBLE, H5::DataSpace(1, dims_t3))
        .write(t3.data(), H5::PredType::NATIVE_DOUBLE);

    // ---- metadata ----
    auto write_attr = [&](const std::string& name, double value) {
        H5::DataSpace attr_space(H5S_SCALAR);
        auto attr = file.createAttribute(name, H5::PredType::NATIVE_DOUBLE, attr_space);
        attr.write(H5::PredType::NATIVE_DOUBLE, &value);
    };

    write_attr("dt", dt);
    write_attr("stepdur1", (double)stepdur1);
    write_attr("interval1", interval1);
    write_attr("stepdur2", (double)stepdur2);
    write_attr("interval2", interval2);
    write_attr("t2_wait_sec", WaitTime_sec);

    // ---- 追加：変換済みの値・単位も HDF5 に保存 ----
    write_attr("t2_wait_value", tinfo.value);

    std::string unit_c = tinfo.unit + '\0';

    // unit は string なので別処理
    H5::StrType strType(H5::PredType::C_S1, unit_c.size());
    auto attr = file.createAttribute("t2_wait_unit", strType, H5::DataSpace(H5S_SCALAR));
    attr.write(strType, unit_c.c_str());
}
