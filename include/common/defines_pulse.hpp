#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <memory>
#include <vector>
#include <complex>
#include "enum_defines.hpp"
#include "hamiltonian_wrapper.h"
#include "defines_heom_engine.hpp"
#include "heom_engine_cpu_classes.hpp"




template<typename EigenMatType, typename R>
class Oprator_CPU;




struct Data_GRID{
        int Rd;
        float domg;
        int TGRID;
        int Stepdur;

    Data_GRID()=default;

        //[cm-1],[cm-1],[s],[s]
    Data_GRID(float domg_max,float Nyquist_minimum,float Observe_limit,float dt){
    double Cm_1_to_s_1 = 2.0*PI*100.0*light_speed;
    int datas,n0,Rd0;
    datas=2.0*Nyquist_minimum/domg_max;

    int nn=1;
    while(pow(2,nn)<datas)nn+=1;
    
    Rd0=pow(2,nn);

    n0=1;

    while(2*Nyquist_minimum<=2.0*PI/(float(n0)*(dt))/Cm_1_to_s_1){
        n0+=1; 
    }
    if(n0==1){
        std::cout << "this calc is impossible"<< std::endl;

    }

    n0-=1;

    for(int i=n0;i>-1;i--){
        if(i==0){
        std::cout << "this calc is impossible"<< std::endl;
        
    }
            float domg0=2.0*PI/(float(i*Rd0)*(dt))/Cm_1_to_s_1;
            if(domg_max<domg0){
                if(2*Nyquist_minimum<=2.0*PI/(float(i)*(dt))/Cm_1_to_s_1){
                Stepdur=i+1;
                break;
                }
                else {
                    std::cout << "this calc is impossible"<< std::endl;
                    
                }
            }
    }

    Rd=Rd0;
    TGRID=Observe_limit/(dt*float(Stepdur));
    TGRID=TGRID+(Stepdur-TGRID%Stepdur);
    domg=(2.0*PI)/(float(Rd)*float(Stepdur)*(dt))/Cm_1_to_s_1;
    }

};

struct Pulse_Info{
    std::vector<std::shared_ptr<OperatorWrapper>> Pulse_Operator;
    Opr_Type OprType;


    Pulse_Type PType;
    std::complex<double> Operator_Constant;
    double Pulse_Square;
    double begin_time_dependent;//[s]
    double fin_time_dependent;//[s]
    std::function<double(double)> func;
};

inline void bind_Pulse_Info(pybind11::module_ &m)
{
    py::class_<Pulse_Info, std::shared_ptr<Pulse_Info>>(m, "Pulse_Info")
        .def(py::init<>())  // default constructor
        .def(py::init<
                const std::vector<std::shared_ptr<OperatorWrapper>> &,
                Opr_Type,
                Pulse_Type,
                std::complex<double>,
                double,
                double,
                double,
                std::function<double(double)>
            >(),
            py::arg("Pulse_Operator"),
            py::arg("OprType"),
            py::arg("PType"),
            py::arg("Operator_Constant"),
            py::arg("Pulse_Square") = 1.0,
            py::arg("begin_time_dependent") = 0.0,
            py::arg("fin_time_dependent") = 0.0,
            py::arg("func") = std::function<double(double)>([](double){ return 1.0; })
        )

        .def_readwrite("Pulse_Operator", &Pulse_Info::Pulse_Operator)
        .def_readwrite("OprType",        &Pulse_Info::OprType)
        .def_readwrite("PType",          &Pulse_Info::PType)
        .def_readwrite("Operator_Constant",   &Pulse_Info::Operator_Constant)
        .def_readwrite("Pulse_Square",   &Pulse_Info::Pulse_Square)
        .def_readwrite("begin_time_dependent", &Pulse_Info::begin_time_dependent)
        .def_readwrite("fin_time_dependent",   &Pulse_Info::fin_time_dependent)
        .def_readwrite("func",                &Pulse_Info::func);
}


struct One_D_params {
public:

    std::vector<std::vector<std::shared_ptr<Pulse_Info>>> Pulse_Infos;

    int console_duration;
    double domg_max;
    double Nyquist_minimum;
    double Observe_limit1;

    Data_GRID GRIDInfoT1;

    One_D_params() = default;

    One_D_params(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
                 const int console_duration_arg,
                 const double domg_max_arg,
                 const double Nyquist_minimum_arg,
                 const double Observe_limit1_arg)
        : console_duration(console_duration_arg),
          domg_max(domg_max_arg),
          Nyquist_minimum(Nyquist_minimum_arg),
          Observe_limit1(Observe_limit1_arg)
    {
        GRIDInfoT1 = Data_GRID(domg_max,
                               Nyquist_minimum,
                               Observe_limit1,
                               Enginepara_arg->dt);
    }
};



inline void bind_One_D_params(py::module_ &m){
    py::class_<One_D_params, std::shared_ptr<One_D_params>>(m, "One_D_params")
        .def(py::init<>())
        .def(py::init<
                const std::shared_ptr<Heom_engine_params>&,
                const int,
                const double,
                const double,
                const double
            >(),
            py::arg("Enginepara_arg"),
            py::arg("console_duration_arg"),
            py::arg("domg_max_arg"),
            py::arg("Nyquist_minimum_arg"),
            py::arg("Observe_limit1_arg")
        )

        // Python 側から Pulse_Infos を自由に構築できるようにする
        .def_readwrite("Pulse_Infos", &One_D_params::Pulse_Infos)

        .def_readwrite("console_duration", &One_D_params::console_duration)
        .def_readwrite("domg_max",         &One_D_params::domg_max)
        .def_readwrite("Nyquist_minimum",  &One_D_params::Nyquist_minimum)
        .def_readwrite("Observe_limit1",   &One_D_params::Observe_limit1)
        ;
}

struct Two_D_params {
public:

    std::vector<std::vector<std::shared_ptr<Pulse_Info>>> Pulse_Infos;

    int console_duration;
    double domg_max1;
    double Nyquist_minimum1;
    double Observe_limit1;
    double domg_max2;
    double Nyquist_minimum2;
    double Observe_limit2;

    Data_GRID GRIDInfoT1;
    Data_GRID GRIDInfoT2;


    Two_D_params() = default;

    Two_D_params(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
                 const int console_duration_arg,
                 const double domg_max1_arg,
                 const double Nyquist_minimum1_arg,
                 const double Observe_limit1_arg,
                 const double domg_max2_arg,
                 const double Nyquist_minimum2_arg,
                 const double Observe_limit2_arg)
        : console_duration(console_duration_arg),
          domg_max1(domg_max1_arg),
          Nyquist_minimum1(Nyquist_minimum1_arg),
          Observe_limit1(Observe_limit1_arg),
          domg_max2(domg_max2_arg),
          Nyquist_minimum2(Nyquist_minimum2_arg),
          Observe_limit2(Observe_limit2_arg)
    {
        GRIDInfoT1 = Data_GRID(domg_max1,
                               Nyquist_minimum1,
                               Observe_limit1,
                               Enginepara_arg->dt);


        GRIDInfoT2 = Data_GRID(domg_max2,
                               Nyquist_minimum2,
                               Observe_limit2,
                               Enginepara_arg->dt);
    }
};

inline void bind_Two_D_params(py::module_ &m)
{
    py::class_<Two_D_params, std::shared_ptr<Two_D_params>>(m, "Two_D_params")
        .def(py::init<>())
        .def(py::init<
                const std::shared_ptr<Heom_engine_params>&,
                const int,
                const double,
                const double,
                const double,
                const double,
                const double,
                const double
            >(),
            py::arg("Enginepara_arg"),
            py::arg("console_duration_arg"),
            py::arg("domg_max1_arg"),
            py::arg("Nyquist_minimum1_arg"),
            py::arg("Observe_limit1_arg"),
            py::arg("domg_max2_arg"),
            py::arg("Nyquist_minimum2_arg"),
            py::arg("Observe_limit2_arg")
        )

        .def_readwrite("Pulse_Infos", &Two_D_params::Pulse_Infos)

        .def_readwrite("console_duration", &Two_D_params::console_duration)
        .def_readwrite("domg_max1",       &Two_D_params::domg_max1)
        .def_readwrite("Nyquist_minimum1", &Two_D_params::Nyquist_minimum1)
        .def_readwrite("Observe_limit1",  &Two_D_params::Observe_limit1)

        .def_readwrite("domg_max2",       &Two_D_params::domg_max2)
        .def_readwrite("Nyquist_minimum2", &Two_D_params::Nyquist_minimum2)
        .def_readwrite("Observe_limit2",  &Two_D_params::Observe_limit2)
        ;
}



struct Three_D_Slice_params {
public:

    std::vector<std::vector<std::shared_ptr<Pulse_Info>>> Pulse_Infos;

    int console_duration;
    double domg_max1;
    double Nyquist_minimum1;
    double Observe_limit1;
    double Wait_time;
    double domg_max2;
    double Nyquist_minimum2;
    double Observe_limit2;
    bool Is_population_state_only;

    Data_GRID GRIDInfoT1;
    int Wait_step;
    Data_GRID GRIDInfoT2;


    Three_D_Slice_params() = default;

    Three_D_Slice_params(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
                 const int console_duration_arg,
                 const double domg_max1_arg,
                 const double Nyquist_minimum1_arg,
                 const double Observe_limit1_arg,
                 const double Wait_time_arg,
                 const double domg_max2_arg,
                 const double Nyquist_minimum2_arg,
                 const double Observe_limit2_arg,
                 const bool Is_population_state_only_arg)
        : console_duration(console_duration_arg),
          domg_max1(domg_max1_arg),
          Nyquist_minimum1(Nyquist_minimum1_arg),
          Observe_limit1(Observe_limit1_arg),
          Wait_time(Wait_time_arg),
          domg_max2(domg_max2_arg),
          Nyquist_minimum2(Nyquist_minimum2_arg),
          Observe_limit2(Observe_limit2_arg),
          Is_population_state_only(Is_population_state_only_arg)
    {
        GRIDInfoT1 = Data_GRID(domg_max1,
                               Nyquist_minimum1,
                               Observe_limit1,
                               Enginepara_arg->dt);

        Wait_step=Wait_time/Enginepara_arg->dt;

        GRIDInfoT2 = Data_GRID(domg_max2,
                               Nyquist_minimum2,
                               Observe_limit2,
                               Enginepara_arg->dt);
    }
};

inline void bind_Three_D_Slice_params(py::module_ &m)
{
    py::class_<Three_D_Slice_params, std::shared_ptr<Three_D_Slice_params>>(m, "Three_D_Slice_params")
        .def(py::init<>())
        .def(py::init<
                const std::shared_ptr<Heom_engine_params>&,
                const int,
                const double,
                const double,
                const double,
                const double,
                const double,
                const double,
                const double,
                const bool
            >(),
            py::arg("Enginepara_arg"),
            py::arg("console_duration_arg"),
            py::arg("domg_max1_arg"),
            py::arg("Nyquist_minimum1_arg"),
            py::arg("Observe_limit1_arg"),
            py::arg("Wait_time_arg"),
            py::arg("domg_max2_arg"),
            py::arg("Nyquist_minimum2_arg"),
            py::arg("Observe_limit2_arg"),
            py::arg("Is_population_state_only_arg")
        )

        .def_readwrite("Pulse_Infos", &Three_D_Slice_params::Pulse_Infos)

        .def_readwrite("console_duration", &Three_D_Slice_params::console_duration)
        .def_readwrite("domg_max1",       &Three_D_Slice_params::domg_max1)
        .def_readwrite("Nyquist_minimum1", &Three_D_Slice_params::Nyquist_minimum1)
        .def_readwrite("Observe_limit1",  &Three_D_Slice_params::Observe_limit1)

        .def_readwrite("Wait_time",       &Three_D_Slice_params::Wait_time)
        .def_readwrite("Wait_step",       &Three_D_Slice_params::Wait_step)

        .def_readwrite("domg_max2",       &Three_D_Slice_params::domg_max2)
        .def_readwrite("Nyquist_minimum2", &Three_D_Slice_params::Nyquist_minimum2)
        .def_readwrite("Observe_limit2",  &Three_D_Slice_params::Observe_limit2)
        .def_readwrite("Is_population_state_only",  &Three_D_Slice_params::Is_population_state_only)
        ;
}
