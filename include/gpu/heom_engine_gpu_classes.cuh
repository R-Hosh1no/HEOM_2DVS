#pragma once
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
#include "matrix_wrapper.hpp"
#include "bath_wrapper.h"
#include "defines_heom_engine.hpp"
#include "hamiltonian_wrapper.h"
#include "enum_defines.hpp"
#include "constants.h"
#include <complex>
#include <memory>
#include <vector>
#include <map>
#include <queue>
#include <cmath>
#include <complex>

#include "gpu_defines_csr.cuh"
#include "gpu_matrix_mult.cuh"

#include "transporter_eigen_thrust.cuh"




template <typename R>
class Oprator_GPU{

    Matrix_Format Matform;


    //DENSE
    cublasHandle_t cublashandle=nullptr;
    thrust::device_vector<thrust::complex<R>> DenseMatGPU;
    std::unique_ptr<HEOM_DenseGeMM<R>> DenseMultClass=nullptr;

    //SPARSE
    cusparseHandle_t cusparsehandle=nullptr;
    DeviceCSR<R> SparseMatGPU;
    std::unique_ptr<HEOM_SparseSpMM<R>> SparseMultClass=nullptr;

    public:

    template <typename CPUEigenMatType,typename R2>
    Oprator_GPU(const Oprator_CPU<CPUEigenMatType,R2> &opr_cpu,long Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):cublashandle(cublashandle_ext),cusparsehandle(cusparsehandle_ext){
        LOG_FUNCTION_CALL();

        Matform=opr_cpu.Matform;

        if(Matform==Matrix_Format::SPARSE){ 
            EigentoThrustWrapper(opr_cpu.SparseH,SparseMatGPU);
            SparseMultClass=std::make_unique<HEOM_SparseSpMM<R>>(cusparsehandle,SparseMatGPU,opr_cpu.fullmatsize*opr_cpu.fullmatsize,Nh);
            

        }
        else if(Matform==Matrix_Format::DENSE){
            EigentoThrustWrapper(opr_cpu.DenseH,DenseMatGPU);
            DenseMultClass=std::make_unique<HEOM_DenseGeMM<R>>(cublashandle,DenseMatGPU,opr_cpu.fullmatsize*opr_cpu.fullmatsize);

        }


    }


    void Mult_Operator_Add(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R> scala_a= thrust::complex<R>(1.0,0.0))const {
        LOG_FUNCTION_CALL();
        if(Matform==Matrix_Format::SPARSE)SparseMultClass->MultAdd(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass->MultAdd(input,output,scala_a) ;

    }

    void Mult_Operator_Assign(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R> scala_a= thrust::complex<R>(1.0,0.0))const {
        LOG_FUNCTION_CALL();
        if(Matform==Matrix_Format::SPARSE)SparseMultClass->MultAssign(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass->MultAssign(input,output,scala_a);

    }

    ~Oprator_GPU(){
        LOG_FUNCTION_CALL();
    }

    Oprator_GPU(const Oprator_GPU&) = delete;
    Oprator_GPU& operator=(const Oprator_GPU&) = delete;
    Oprator_GPU(Oprator_GPU&&) = delete;
    Oprator_GPU& operator=(Oprator_GPU&&) = delete;


};




/////////////////////////////ADO Connection/////////////////////

template <typename R>
struct Bath_Info_H_GPU{
    thrust::complex<R> dphi_x; //std::complex<R> phi_x;
    thrust::complex<R> dtheta0_o;//std::complex<R> theta0_o;
    thrust::device_vector<thrust::complex<R>> dthetan_x;//std::vector<std::complex<R>> thetan_x;
    bool Is_gzi_xx_zero;
    thrust::complex<R> dgzi_xx;//std::complex<R> gzi_xx;
    int jsize;
    thrust::device_vector<thrust::complex<R>> dnu;//std::vector<std::complex<R>> nu;
    //--int max_level_bath;


    //--int Vgroup;
    Matrix_Format Matform;
    //Dense
    //EigenMatType Dense_CommV;
    //EigenMatType Dense_AntiCommV;
    cublasHandle_t cublashandle=nullptr;
    std::unique_ptr<HEOM_DenseGeMM<R>> DenseMultClass_CommV;
    std::unique_ptr<HEOM_DenseGeMM<R>> DenseMultClass_AntiCommV;

    //Sparse
    //Eigen::SparseMatrix<std::complex<R>> Sparse_CommV;
    //Eigen::SparseMatrix<std::complex<R>> Sparse_AntiCommV;
    cusparseHandle_t cusparsehandle=nullptr ;
    
    std::unique_ptr<HEOM_SparseSpMM<R>> SparseMultClass_CommV;
    std::unique_ptr<HEOM_SparseSpMM<R>> SparseMultClass_AntiCommV;

    //////
    thrust::device_vector<int> dup;//std::vector<std::vector<int>> up={};//[ADO][Pade]
    thrust::device_vector<int> ddown;//std::vector<std::vector<int>> down={};
    thrust::device_vector<R> dposi;//std::vector<std::vector<int>> posi={};

    thrust::device_vector<R> dphi_scale;
    thrust::device_vector<R> dtheta_scale;

    template <typename CPUEigenMatType,typename R2>
    Bath_Info_H_GPU(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,const Bath_Info_H<CPUEigenMatType,R2> &Bath_Info_H_CPU,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):cublashandle(cublashandle_ext),cusparsehandle(cusparsehandle_ext){
        LOG_FUNCTION_CALL();

        int vecsize_pow2=Enginepara_arg->vecsize_pow2;
        Matform=Enginepara_arg->Mformat;
        int Nh=Bath_Info_H_CPU.up.size();



        dphi_x     = toThrustComplex<R>(Bath_Info_H_CPU.phi_x);
        dtheta0_o  = toThrustComplex<R>(Bath_Info_H_CPU.theta0_o);
        dgzi_xx    = toThrustComplex<R>(Bath_Info_H_CPU.gzi_xx);

        Is_gzi_xx_zero = Bath_Info_H_CPU.Is_gzi_xx_zero;
        jsize          = Bath_Info_H_CPU.jsize;


        dthetan_x.resize(Bath_Info_H_CPU.thetan_x.size());
        for (int i = 0; i < Bath_Info_H_CPU.thetan_x.size(); ++i)dthetan_x[i] = toThrustComplex<R>(Bath_Info_H_CPU.thetan_x[i]);

        dnu.resize(Bath_Info_H_CPU.nu.size());
        for (int i = 0; i < Bath_Info_H_CPU.nu.size(); ++i)dnu[i] = toThrustComplex<R>(Bath_Info_H_CPU.nu[i]);


        dup.resize(Nh*jsize);
        for (int i = 0; i < Nh; ++i){
            for (int j = 0; j < jsize; ++j){
                dup[i*jsize+j]=Bath_Info_H_CPU.up[i][j];
            }
        }

        ddown.resize(Nh*jsize);
        for (int i = 0; i < Nh; ++i){
            for (int j = 0; j < jsize; ++j){
                ddown[i*jsize+j]=Bath_Info_H_CPU.down[i][j];
            }
        }


        dposi.resize(Nh*jsize);
        for (int i = 0; i < Nh; ++i){
            for (int j = 0; j < jsize; ++j){
                dposi[i*jsize+j]=Bath_Info_H_CPU.posi[i][j];
            }
        }

        dphi_scale.resize(Nh*jsize);
        for (int i = 0; i < Nh; ++i){
            for (int j = 0; j < jsize; ++j){
                dphi_scale[i*jsize+j]=Bath_Info_H_CPU.phi_scale[i][j];
            }
        }

        dtheta_scale.resize(Nh*jsize);
        for (int i = 0; i < Nh; ++i){
            for (int j = 0; j < jsize; ++j){
                dtheta_scale[i*jsize+j]=Bath_Info_H_CPU.theta_scale[i][j];
            }
        }

        



        if(Matform==Matrix_Format::SPARSE){

            DeviceCSR<R> SparseMatGPU;


            EigentoThrustWrapper(Bath_Info_H_CPU.Sparse_CommV,SparseMatGPU);
            SparseMultClass_CommV=std::make_unique<HEOM_SparseSpMM<R>>(cusparsehandle,SparseMatGPU,vecsize_pow2,Nh);

            EigentoThrustWrapper(Bath_Info_H_CPU.Sparse_AntiCommV,SparseMatGPU);
            SparseMultClass_AntiCommV=std::make_unique<HEOM_SparseSpMM<R>>(cusparsehandle,SparseMatGPU,vecsize_pow2,Nh);
            

        }
        else if(Matform==Matrix_Format::DENSE){


            thrust::device_vector<thrust::complex<R>> DenseMatGPU;

            
            EigentoThrustWrapper(Bath_Info_H_CPU.Dense_CommV,DenseMatGPU);
            DenseMultClass_CommV=std::make_unique<HEOM_DenseGeMM<R>>(cublashandle,DenseMatGPU,vecsize_pow2);

            EigentoThrustWrapper(Bath_Info_H_CPU.Dense_AntiCommV,DenseMatGPU);
            DenseMultClass_AntiCommV=std::make_unique<HEOM_DenseGeMM<R>>(cublashandle,DenseMatGPU,vecsize_pow2);

        }


            
    


    }



    void Mult_Comm_Operator_Add(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R> scala_a= thrust::complex<R>(1.0,0.0))const {

        if(Matform==Matrix_Format::SPARSE)SparseMultClass_CommV->MultAdd(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass_CommV->MultAdd(input,output,scala_a) ;

    }

    void Mult_Comm_Operator_Assign(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R> scala_a= thrust::complex<R>(1.0,0.0))const {

        if(Matform==Matrix_Format::SPARSE)SparseMultClass_CommV->MultAssign(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass_CommV->MultAssign(input,output,scala_a);

    }


    void Mult_AntiComm_Operator_Add(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R>scala_a = thrust::complex<R>(1.0,0.0))const {

        if(Matform==Matrix_Format::SPARSE)SparseMultClass_AntiCommV->MultAdd(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass_AntiCommV->MultAdd(input,output,scala_a) ;

    }

    void Mult_AntiComm_Operator_Assign(const thrust::device_vector<thrust::complex<R>>  &input,thrust::device_vector<thrust::complex<R>>  &output,const thrust::complex<R>scala_a = thrust::complex<R>(1.0,0.0))const {

        if(Matform==Matrix_Format::SPARSE)SparseMultClass_AntiCommV->MultAssign(input,output,scala_a);
        else if(Matform==Matrix_Format::DENSE)DenseMultClass_AntiCommV->MultAssign(input,output,scala_a);

    }

    ~Bath_Info_H_GPU(){
        LOG_FUNCTION_CALL();
    }

    Bath_Info_H_GPU(const Bath_Info_H_GPU&) = delete;
    Bath_Info_H_GPU& operator=(const Bath_Info_H_GPU&) = delete;
    Bath_Info_H_GPU(Bath_Info_H_GPU&&) = delete;
    Bath_Info_H_GPU& operator=(Bath_Info_H_GPU&&) = delete;

};

template < typename R>
class Hierarchy_Bath_GPU {
public:

    std::vector<std::unique_ptr<Bath_Info_H_GPU<R>>> BathInfos_GPU;


    template <typename CPUEigenMatType,typename R2>
    Hierarchy_Bath_GPU(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,const Hierarchy_Bath<CPUEigenMatType,R2> &Hierarchy_Bath_CPU,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext)
    {
        LOG_FUNCTION_CALL();

        BathInfos_GPU.reserve(Hierarchy_Bath_CPU.BathInfos.size());

        for (const auto& bath : Hierarchy_Bath_CPU.BathInfos) {
            BathInfos_GPU.emplace_back(
                std::make_unique<Bath_Info_H_GPU<R>>(Enginepara_arg, bath,cublashandle_ext,cusparsehandle_ext)
            );
        }
    }

    Hierarchy_Bath_GPU(const Hierarchy_Bath_GPU&) = delete;
    Hierarchy_Bath_GPU& operator=(const Hierarchy_Bath_GPU&) = delete;
    Hierarchy_Bath_GPU(Hierarchy_Bath_GPU&&) = delete;
    Hierarchy_Bath_GPU& operator=(Hierarchy_Bath_GPU&&) = delete;
};

