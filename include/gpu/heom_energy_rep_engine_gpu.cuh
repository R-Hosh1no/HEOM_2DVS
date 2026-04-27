#pragma once
#include <omp.h>
#include "Logger.h"
#include "matrix_wrapper.hpp"
#include "bath_wrapper.h"
#include "defines_heom_engine.hpp"
#include "hamiltonian_wrapper.h"
#include "heom_engine_cpu_classes.hpp"
#include "timedev_gpu.cuh"
#include "calc_type_gpu.cuh"

#include <eigen3/Eigen/Dense>
#include <string>
#include <memory>
#include <vector>
#include <complex>
#include <cublas_v2.h>
#include <cusparse.h>


namespace py = pybind11;


class HEOM_Energy_engine_gpu {
    std::shared_ptr<Heom_engine_params> Enginepara=nullptr;
    std::vector<std::shared_ptr<OperatorWrapper>> Hamiltonian_;


    std::unique_ptr<time_dev_gpu<float>> Tdevclassf=nullptr;
    Oprator_CPU<Eigen::MatrixXcf,float> Hamiltonfull_f;
    Hierarchy_Bath<Eigen::MatrixXcf,float> Bathf;

    std::unique_ptr<time_dev_gpu<double>> Tdevclassd=nullptr;
    Oprator_CPU<Eigen::MatrixXcd,double> Hamiltonfull_d;
    Hierarchy_Bath<Eigen::MatrixXcd,double> Bathd;

    cusparseHandle_t cusparsehandle;
    cublasHandle_t cublashandle;


    
    
public:
    HEOM_Energy_engine_gpu(
        const std::string& project_name,
        Precision_Format Pformat_arg,
        Matrix_Format Mformat_arg,
        std::shared_ptr<Heom_engine_params> &Enginepara_arg,
        std::shared_ptr<Heom_bath_params> &bathpara_arg,
        const std::vector<std::shared_ptr<OperatorWrapper>>& Hamiltonian,
        const std::vector<std::shared_ptr<BathWrapper>>& baths
        );
    
    bool Calc_Equilibration_gpu(std::shared_ptr<Equilibration_params> &Equilibrationpara_arg){
        LOG_FUNCTION_CALL();
        if(Enginepara->Pformat==Precision_Format::FLOAT){
            Oprator_CPU<Eigen::MatrixXcf,float> HamiltonLeftf=Oprator_CPU<Eigen::MatrixXcf,float>(Enginepara,Hamiltonian_,Enginepara->Mformat,Opr_Type::Left);
            Equilibrationgpu<Eigen::MatrixXcf,float> instance(HamiltonLeftf,Enginepara,Equilibrationpara_arg,Bathf,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            Oprator_CPU<Eigen::MatrixXcd,double> HamiltonLeftd=Oprator_CPU<Eigen::MatrixXcd,double>(Enginepara,Hamiltonian_,Enginepara->Mformat,Opr_Type::Left);
            Equilibrationgpu<Eigen::MatrixXcd,double> instance(HamiltonLeftd,Enginepara,Equilibrationpara_arg,Bathd,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassd);
        }

    }

    bool Calc_1D_gpu(std::shared_ptr<One_D_params> & OneDpara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            OneD_gpu<Eigen::MatrixXcf,float> instance(Hamiltonfull_f,Enginepara,OneDpara,Bathf,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            OneD_gpu<Eigen::MatrixXcd,double> instance(Hamiltonfull_d,Enginepara,OneDpara,Bathd,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassd);
        }

        
    }

    bool Calc_2D_gpu(std::shared_ptr<Two_D_params> & TwoDpara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            TwoD_gpu<Eigen::MatrixXcf,float> instance(Hamiltonfull_f,Enginepara,TwoDpara,Bathf,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            TwoD_gpu<Eigen::MatrixXcd,double> instance(Hamiltonfull_d,Enginepara,TwoDpara,Bathd,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassd);
        }

        
    }

    bool Calc_3D_Slice_gpu(std::shared_ptr<Three_D_Slice_params> & ThreeDSlicepara){
        LOG_FUNCTION_CALL();

        if(Enginepara->Pformat==Precision_Format::FLOAT){
            ThreeD_Slice_gpu<Eigen::MatrixXcf,float> instance(Hamiltonfull_f,Enginepara,ThreeDSlicepara,Bathf,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassf);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            ThreeD_Slice_gpu<Eigen::MatrixXcd,double> instance(Hamiltonfull_d,Enginepara,ThreeDSlicepara,Bathd,cublashandle,cusparsehandle);
            return instance.Impl(Tdevclassd);
        }

        
    }



    std::string get_output_dir(){
        return Enginepara->outputdir;

    }

    ~HEOM_Energy_engine_gpu(){
        if(cublashandle)cublasDestroy(cublashandle);
        if(cusparsehandle)cusparseDestroy(cusparsehandle);

    }
    
};

inline void bind_HEOM_Energy_engine_gpu(py::module_& m)
{
    py::class_<HEOM_Energy_engine_gpu, std::shared_ptr<HEOM_Energy_engine_gpu>>
        (m, "HEOM_Energy_engine_gpu")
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
        .def("Calc_Equilibration_gpu",
             &HEOM_Energy_engine_gpu::Calc_Equilibration_gpu,
             py::arg("Equilibration_params"),
             "Execute equilibration routine on GPU and return True/False."
        )

        // -----------------------------
        // 1D
        // -----------------------------
        .def("Calc_1D_gpu",
             &HEOM_Energy_engine_gpu::Calc_1D_gpu,
             py::arg("OneD_params"),
             "Execute 1D time-domain HEOM propagation on GPU."
        )

        // -----------------------------
        // 2D
        // -----------------------------
        .def("Calc_2D_gpu",
             &HEOM_Energy_engine_gpu::Calc_2D_gpu,
             py::arg("TwoD_params"),
             "Execute 2D time-domain HEOM propagation on GPU."
        )

        // -----------------------------
        // 3D Slice
        // -----------------------------
        .def("Calc_3D_Slice_gpu",
             &HEOM_Energy_engine_gpu::Calc_3D_Slice_gpu,
             py::arg("ThreeD_Slice_params"),
             "Execute 3D time-domain slice HEOM propagation on GPU."
        )

        // -----------------------------
        // Output directory accessor
        // -----------------------------
        .def("get_output_dir",
             &HEOM_Energy_engine_gpu::get_output_dir,
             "Return the output directory used for HDF5 save."
        );
}
