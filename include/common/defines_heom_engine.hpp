#pragma once
#include "Logger.h"
#include "constants.h"
#include "enum_defines.hpp"
#include <string>
#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;



struct Heom_engine_params{
public:

    double dt;
    double omega_const;
    double T;
    Timedev_Type Tdevtype;

    //Internal
    std::string outputdir;
    std::vector<int> Hsize_;
    double omega_nondimconst_sec;
    double dt_nonD;
    double bhw;
    long vecsize;
    long vecsize_pow2;
    int Modes;
    Precision_Format Pformat;
    Matrix_Format Mformat;

    inline Heom_engine_params(
        double dt_arg=1.0e-16,
        double omega_const_arg=4000,
        double T_arg=300,
        Timedev_Type Tdevtype_arg=Timedev_Type::RK4LS
    ) :
        dt(dt_arg),
        omega_const(omega_const_arg),
        T(T_arg),
        Tdevtype(Tdevtype_arg)
    {
        
    }

    void internal_set(const std::string outputdir_arg,const std::vector<int> &Hsize_arg,Precision_Format p,Matrix_Format m){
        LOG_FUNCTION_CALL();
        outputdir=outputdir_arg;
        Hsize_=Hsize_arg;
        Pformat=p;
        Mformat=m;
        omega_nondimconst_sec=2.0*PI*light_speed*100.0*omega_const;
        dt_nonD=dt*omega_nondimconst_sec;
        bhw=(1.0/(kb*T))*hbar*omega_nondimconst_sec;

        std::cout << Hsize_arg[0] << std::endl;
        std::cout << Hsize_arg.size() << std::endl;

        vecsize=1;
        for(int i=0;i<Hsize_arg.size();i++)vecsize*=Hsize_arg[i];
        vecsize_pow2=vecsize*vecsize;

        Modes=Hsize_arg.size();

    }

};



inline void bind_Heom_engine_params(py::module_& m){
    py::class_<Heom_engine_params,std::shared_ptr<Heom_engine_params>>(m, "Heom_engine_params")
        .def(py::init<
            double, double, double, Timedev_Type>(),
             py::arg("dt") = 1.0e-16,
             py::arg("omega_const") = 4000,
             py::arg("T") = 300,
             py::arg("Tdevtype") = Timedev_Type::RK4LS
        )
        .def_readwrite("dt", &Heom_engine_params::dt)
        .def_readwrite("omega_const", &Heom_engine_params::omega_const)
        .def_readwrite("T", &Heom_engine_params::T)
        .def_readwrite("Tdevtype", &Heom_engine_params::Tdevtype);
}


struct Heom_bath_params{
    ADO_Construction_Type ADOConstructionType;
    int max_level;
    double Tolerance_Constant;

    inline Heom_bath_params(ADO_Construction_Type ADOConstructionType_arg,const int max_level_arg){
        if (ADOConstructionType_arg != ADO_Construction_Type::Maxlevel) {
            throw std::logic_error("Heom_bath_params : type mismatch: int");
        }
        ADOConstructionType=ADOConstructionType_arg;
        max_level=max_level_arg;



    }

    inline Heom_bath_params(ADO_Construction_Type ADOConstructionType_arg,const double Tolerance_Constant_arg){
        if (ADOConstructionType_arg != ADO_Construction_Type::Tolerance) {
            throw std::logic_error("Heom_bath_params : type mismatch: double");
        }

        ADOConstructionType=ADOConstructionType_arg;
        Tolerance_Constant=Tolerance_Constant_arg;

    }

    template<typename T>
    Heom_bath_params(ADO_Construction_Type, T) = delete;

};

inline void bind_Heom_bath_params(py::module_& m){
    py::class_<Heom_bath_params,std::shared_ptr<Heom_bath_params>>(m, "Heom_bath_params")
        .def(py::init<ADO_Construction_Type, int>(),
             py::arg("ADOConstructionType"),
             py::arg("max_level"))
        .def(py::init<ADO_Construction_Type, double>(),
             py::arg("ADOConstructionType"),
             py::arg("Tolerance_Constant"))
        .def_readwrite("ADOConstructionType", &Heom_bath_params::ADOConstructionType)
        .def_readwrite("max_level", &Heom_bath_params::max_level)
        .def_readwrite("Tolerance_Constant", &Heom_bath_params::Tolerance_Constant);
}



struct Equilibration_params{
    public:
    int steps;
    int record_duration;
    int console_duration;
    bool Is_ground_only;

    inline Equilibration_params(int steps_arg=10000,int record_duration_arg=10,int console_duration_arg=10,bool Is_ground_only_arg=false):
    steps(steps_arg),record_duration(record_duration_arg),console_duration(console_duration_arg),Is_ground_only(Is_ground_only_arg){



    }

};

inline void bind_Equilibration_params(py::module_& m){
    py::class_<Equilibration_params,std::shared_ptr<Equilibration_params>>(m, "Equilibration_params")
        .def(py::init<int, int, int,bool>(),
             py::arg("steps") = 10000,
             py::arg("record_duration") = 10,
             py::arg("console_duration") = 10,
             py::arg("Is_ground_only") = false)
        .def_readwrite("steps", &Equilibration_params::steps)
        .def_readwrite("record_duration", &Equilibration_params::record_duration)
        .def_readwrite("console_duration", &Equilibration_params::console_duration)
        .def_readwrite("Is_ground_only", &Equilibration_params::Is_ground_only);
}
