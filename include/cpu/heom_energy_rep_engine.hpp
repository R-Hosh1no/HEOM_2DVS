#pragma once
#include <omp.h>
#include "Logger.h"
#include "matrix_wrapper.hpp"
#include "bath_wrapper.h"
#include "defines_heom_engine.hpp"
#include "hamiltonian_wrapper.h"
#include "heom_engine_cpu_classes.hpp"
#include "timedev_cpu.hpp"
#include "calc_type_cpu.hpp"

#include <eigen3/Eigen/Dense>
#include <string>
#include <memory>
#include <vector>
#include <complex>


namespace py = pybind11;


class HEOM_Energy_engine_cpu {
    std::shared_ptr<Heom_engine_params> Enginepara=nullptr;
    std::vector<std::shared_ptr<OperatorWrapper>> Hamiltonian_;


    std::unique_ptr<time_dev_cpu<Eigen::MatrixXcf,float>> Tdevclassf=nullptr;
    Oprator_CPU<Eigen::MatrixXcf,float> Hamiltonfull_f;
    Hierarchy_Bath<Eigen::MatrixXcf,float> Bathf;

    std::unique_ptr<time_dev_cpu<Eigen::MatrixXcd,double>> Tdevclassd=nullptr;
    Oprator_CPU<Eigen::MatrixXcd,double> Hamiltonfull_d;
    Hierarchy_Bath<Eigen::MatrixXcd,double> Bathd;
    
public:
    HEOM_Energy_engine_cpu(
        const std::string& project_name,
        Precision_Format Pformat_arg,
        Matrix_Format Mformat_arg,
        std::shared_ptr<Heom_engine_params> &Enginepara_arg,
        std::shared_ptr<Heom_bath_params> &bathpara_arg,
        const std::vector<std::shared_ptr<OperatorWrapper>>& Hamiltonian,
        const std::vector<std::shared_ptr<BathWrapper>>& baths
        );
    
    bool Calc_Equilibration_cpu(std::shared_ptr<Equilibration_params> &Equilibrationpara_arg){
        LOG_FUNCTION_CALL();
        if(Enginepara->Pformat==Precision_Format::FLOAT){
            Oprator_CPU<Eigen::MatrixXcf,float> HamiltonLeftf=Oprator_CPU<Eigen::MatrixXcf,float>(Enginepara,Hamiltonian_,Enginepara->Mformat,Opr_Type::Left);
            Equilibrationcpu<Eigen::MatrixXcf,float> instance=Equilibrationcpu<Eigen::MatrixXcf,float>(HamiltonLeftf,Enginepara,Equilibrationpara_arg,Bathf);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            Oprator_CPU<Eigen::MatrixXcd,double> HamiltonLeftd=Oprator_CPU<Eigen::MatrixXcd,double>(Enginepara,Hamiltonian_,Enginepara->Mformat,Opr_Type::Left);
            Equilibrationcpu<Eigen::MatrixXcd,double> instance=Equilibrationcpu<Eigen::MatrixXcd,double>(HamiltonLeftd,Enginepara,Equilibrationpara_arg,Bathd);
            return instance.Impl(Tdevclassd);
        }

    }

    bool Calc_1D_cpu(std::shared_ptr<One_D_params> & OneDpara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            OneD_cpu<Eigen::MatrixXcf,float> instance=OneD_cpu<Eigen::MatrixXcf,float>(Hamiltonfull_f,Enginepara,OneDpara,Bathf);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            OneD_cpu<Eigen::MatrixXcd,double> instance=OneD_cpu<Eigen::MatrixXcd,double>(Hamiltonfull_d,Enginepara,OneDpara,Bathd);
            return instance.Impl(Tdevclassd);
        }

        
    }

    bool Calc_2D_cpu(std::shared_ptr<Two_D_params> & TwoDpara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            TwoD_cpu<Eigen::MatrixXcf,float> instance=TwoD_cpu<Eigen::MatrixXcf,float>(Hamiltonfull_f,Enginepara,TwoDpara,Bathf);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            TwoD_cpu<Eigen::MatrixXcd,double> instance=TwoD_cpu<Eigen::MatrixXcd,double>(Hamiltonfull_d,Enginepara,TwoDpara,Bathd);
            return instance.Impl(Tdevclassd);
        }

        
    }

    bool Calc_3D_Slice_cpu(std::shared_ptr<Three_D_Slice_params> & ThreeDSlicepara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            ThreeD_Slice_cpu<Eigen::MatrixXcf,float> instance=ThreeD_Slice_cpu<Eigen::MatrixXcf,float>(Hamiltonfull_f,Enginepara,ThreeDSlicepara,Bathf);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            ThreeD_Slice_cpu<Eigen::MatrixXcd,double> instance=ThreeD_Slice_cpu<Eigen::MatrixXcd,double>(Hamiltonfull_d,Enginepara,ThreeDSlicepara,Bathd);
            return instance.Impl(Tdevclassd);
        }

        
    }



    std::string get_output_dir(){
        return Enginepara->outputdir;

    }
    
};


inline void bind_HEOM_Energy_engine_cpu(py::module_& m)
{
    py::class_<HEOM_Energy_engine_cpu, std::shared_ptr<HEOM_Energy_engine_cpu>>
        (m, "HEOM_Energy_engine_cpu")
        .def(py::init<
                 const std::string&,
                 Precision_Format,
                 Matrix_Format,
                 std::shared_ptr<Heom_engine_params>&,
                 std::shared_ptr<Heom_bath_params> &,
                 const std::vector<std::shared_ptr<OperatorWrapper>>&,
                 const std::vector<std::shared_ptr<BathWrapper>>&
             >(),
             py::arg("project_name"),
             py::arg("Pformat"),
             py::arg("Mformat"),
             py::arg("Enginepara"),
             py::arg("ADOpara"),
             py::arg("Hamiltonian"),
             py::arg("baths")
        )

        // -----------------------------
        // Equilibration
        // -----------------------------
        .def("Calc_Equilibration_cpu",
             &HEOM_Energy_engine_cpu::Calc_Equilibration_cpu,
             py::arg("Equilibration_params"),
             "Execute equilibration routine on CPU and return True/False."
        )

        // -----------------------------
        // 1D
        // -----------------------------
        .def("Calc_1D_cpu",
             &HEOM_Energy_engine_cpu::Calc_1D_cpu,
             py::arg("OneD_params"),
             "Execute 1D time-domain HEOM propagation on CPU."
        )

        // -----------------------------
        // 2D
        // -----------------------------
        .def("Calc_2D_cpu",
             &HEOM_Energy_engine_cpu::Calc_2D_cpu,
             py::arg("TwoD_params"),
             "Execute 2D time-domain HEOM propagation on CPU."
        )

        // -----------------------------
        // 3D Slice
        // -----------------------------
        .def("Calc_3D_Slice_cpu",
             &HEOM_Energy_engine_cpu::Calc_3D_Slice_cpu,
             py::arg("ThreeD_Slice_params"),
             "Execute 3D time-domain slice HEOM propagation on CPU."
        )

        // -----------------------------
        // Output directory accessor
        // -----------------------------
        .def("get_output_dir",
             &HEOM_Energy_engine_cpu::get_output_dir,
             "Return the output directory used for HDF5 save."
        );
}
