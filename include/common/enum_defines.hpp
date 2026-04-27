#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>


namespace py = pybind11;
enum class Opr_Type{
    Left,
    Right,
    Hyper,
    Unitary
};

inline void bind_Operator_format(py::module_& m){
    py::enum_<Opr_Type>(m, "Opr_Type")
        .value("Left", Opr_Type::Left)
        .value("Right", Opr_Type::Right)
        .value("Hyper", Opr_Type::Hyper)
        .value("Unitary", Opr_Type::Unitary)
        .export_values();
}


enum class Matrix_Format{
    SPARSE,
    DENSE
};

inline void bind_Matrix_Format(py::module_& m){
    py::enum_<Matrix_Format>(m, "Matrix_Format")
        .value("SPARSE", Matrix_Format::SPARSE)
        .value("DENSE", Matrix_Format::DENSE)
        .export_values();
}

enum class Precision_Format{
    FLOAT,
    DOUBLE
};

inline void bind_Precision_Format(py::module_& m){
    py::enum_<Precision_Format>(m, "Precision_Format")
        .value("FLOAT", Precision_Format::FLOAT)
        .value("DOUBLE", Precision_Format::DOUBLE)
        .export_values();
}


enum class Timedev_Type{
    RK4LS,
    RK4C
};

inline void bind_Timedev_Type(py::module_& m){
    py::enum_<Timedev_Type>(m, "Timedev_Type")
        .value("RK4LS", Timedev_Type::RK4LS)
        .value("RK4C", Timedev_Type::RK4C)
        .export_values();
}




enum class Pulse_Type{
    IMPULSE_DIRECT,
    IMPULSE_EXP,
    TIME_DEPENDENT
};

inline void bind_Pulse_Type(py::module_ &m) {
    py::enum_<Pulse_Type>(m, "Pulse_Type")
        .value("IMPULSE_DIRECT", Pulse_Type::IMPULSE_DIRECT)
        .value("IMPULSE_EXP", Pulse_Type::IMPULSE_EXP)
        .value("TIME_DEPENDENT", Pulse_Type::TIME_DEPENDENT);
}

enum class ADO_Construction_Type{
    Maxlevel,
    Tolerance
};

inline void bind_ADO_Construction_Type(py::module_& m){
    py::enum_<ADO_Construction_Type>(m, "ADO_Construction_Type")
        .value("Maxlevel", ADO_Construction_Type::Maxlevel)
        .value("Tolerance", ADO_Construction_Type::Tolerance)
        .export_values();
}