#pragma once
#include "Logger.h"
#include <memory>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>
#include "defines_heom_engine.hpp"
#include "axpy_scal.cuh"
#include <iostream>
#include <functional>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <thrust/complex.h>
#include "heom_engine_gpu_classes.cuh"



template<typename EigenMatType, typename R>
class Oprator_CPU;

template<typename EigenMatType, typename R>
class Hierarchy_Bath;



template <typename R>
class Gpu_1step{
    public:
    int Modes;
    int rowsize;
    int colsize;
    cublasHandle_t cublashandle=nullptr;
    cusparseHandle_t cusparsehandle=nullptr;

    thrust::device_vector<thrust::complex<R>> Vx_rho_gpu;//EigenMatType Vx_rho;
    thrust::device_vector<thrust::complex<R>> Vo_rho_gpu;//EigenMatType Vo_rho;
    std::unique_ptr<Oprator_GPU<R>> Hamilton_GPU=nullptr;
    std::unique_ptr<Hierarchy_Bath_GPU<R>> Bath_GPU=nullptr;
    void RK_1step_gpu(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2,const R left,const R right);


    template <typename CPUEigenMatType,typename R2>
    Gpu_1step(const Oprator_CPU<CPUEigenMatType,R2> &Hamilton,const Hierarchy_Bath<CPUEigenMatType,R2> &Bath,const std::shared_ptr<Heom_engine_params> &Enginepara,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):cublashandle(cublashandle_ext),cusparsehandle(cusparsehandle_ext)
    ,Modes(Enginepara->Modes)
    ,rowsize(Enginepara->vecsize_pow2)
    ,colsize(Bath.Nh)            
    ,Vx_rho_gpu(rowsize * colsize)
    ,Vo_rho_gpu(rowsize * colsize)
    {
        LOG_FUNCTION_CALL();

        Hamilton_GPU=std::make_unique<Oprator_GPU<R>>(Hamilton, Bath.Nh,cublashandle,cusparsehandle) ;         
        Bath_GPU=std::make_unique<Hierarchy_Bath_GPU<R>>(Enginepara, Bath,cublashandle,cusparsehandle)   ;


    }

    ~Gpu_1step()=default;
    Gpu_1step(const Gpu_1step&) = delete;
    Gpu_1step& operator=(const Gpu_1step&) = delete;
    Gpu_1step(Gpu_1step&&) = delete;
    Gpu_1step& operator=(Gpu_1step&&) = delete;





};


template <typename R>
class time_dev_gpu{
    R dt_D;
    std::unique_ptr<Gpu_1step<R>> OneStep=nullptr;
    Timedev_Type Tdev;
    cublasHandle_t cublashandle=nullptr;
    cusparseHandle_t cusparsehandle=nullptr;

    public:

    template <typename CPUEigenMatType,typename R2>
    time_dev_gpu(const Oprator_CPU<CPUEigenMatType,R2> &Hamilton,const Hierarchy_Bath<CPUEigenMatType,R2> &Bath,const std::shared_ptr<Heom_engine_params> &Enginepara,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):
    cublashandle(cublashandle_ext),cusparsehandle(cusparsehandle_ext){
        LOG_FUNCTION_CALL();
        cublasCreate(&cublashandle);
        dt_D=Enginepara->dt_nonD;
        Tdev=Enginepara->Tdevtype;

        OneStep=std::make_unique<Gpu_1step<R>>(Hamilton,Bath,Enginepara,cublashandle,cusparsehandle);


    }

    void developT(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2);
    ~time_dev_gpu(){
        LOG_FUNCTION_CALL();
    }

    time_dev_gpu(const time_dev_gpu&) = delete;
    time_dev_gpu& operator=(const time_dev_gpu&) = delete;
    time_dev_gpu(time_dev_gpu&&) = delete;
    time_dev_gpu& operator=(time_dev_gpu&&) = delete;
};



/////////////////////////////////////////////////////////////////////////

template < typename R>
inline __global__ void Bath_Interaction(const int rowsize,const int colsize,const thrust::complex<R>* __restrict__ rho_in,const thrust::complex<R>* __restrict__ rho_Vo,const thrust::complex<R>* __restrict__ rho_Vx,thrust::complex<R>* __restrict__ rho_out,
    const int* __restrict__ up,const int* __restrict__ down,const R* __restrict__ posi_real,const thrust::complex<R>* __restrict__ nu,const int jsize,
    const R* __restrict__ phi_scale,const R* __restrict__ theta_scale,const thrust::complex<R> theta0_o,const thrust::complex<R>* __restrict__ thetan_x
){
    int i=threadIdx.x+blockIdx.x*blockDim.x;

    int N = rowsize * colsize;
    if (i >= N) return;


    int row=i%rowsize;//Density Matrix Number
    int col=i/rowsize;//ADO Number

    thrust::complex<R> acc = thrust::complex<R>(0, 0);

    //j0
    acc+=-rho_in[i]*posi_real[col*jsize+0]*nu[0];

    if(up[col*jsize+0]!=-1)acc+=phi_scale[col*jsize+0]*rho_Vx[up[col*jsize+0]*rowsize+row];
    if(down[col*jsize+0]!=-1)acc+=theta_scale[col*jsize+0]*(
                                        thetan_x[0]*rho_Vx[down[col*jsize+0]*rowsize+row]
                                         +theta0_o*rho_Vo[down[col*jsize+0]*rowsize+row]);

    //j1,2,3...

    for(int j=1;j<jsize;j++){
        acc+=-rho_in[i]*posi_real[col*jsize+j]*nu[j];
        if(up[col*jsize+j]!=-1)acc+=phi_scale[col*jsize+j]*rho_Vx[up[col*jsize+j]*rowsize+row];
        if(down[col*jsize+j]!=-1)acc+=theta_scale[col*jsize+j]*thetan_x[j]*rho_Vx[down[col*jsize+j]*rowsize+row];

    }

     rho_out[i]+=acc;
    


}



template < typename R>
void Gpu_1step<R>::RK_1step_gpu(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2,const R left,const R right){
    LOG_FUNCTION_CALL();
    if(right==0)throw std::runtime_error("Error : RK right constant as right equal 0, may cause div(0).");

    int N = rowsize * colsize;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    //Hx
    Scal_gpu<R>(cublashandle,rho2,left/right);
    this->Hamilton_GPU->Mult_Operator_Add(rho,rho2);

    for(int bath=0;bath<this->Bath_GPU->BathInfos_GPU.size();bath++){


        this->Bath_GPU->BathInfos_GPU[bath]->Mult_AntiComm_Operator_Assign(rho,this->Vo_rho_gpu);
        this->Bath_GPU->BathInfos_GPU[bath]->Mult_Comm_Operator_Assign(rho,this->Vx_rho_gpu);

        if(!Bath_GPU->BathInfos_GPU[bath]->Is_gzi_xx_zero)this->Bath_GPU->BathInfos_GPU[bath]->Mult_Comm_Operator_Add(this->Vx_rho_gpu,rho2,this->Bath_GPU->BathInfos_GPU[bath]->dgzi_xx);

        Bath_Interaction<R><<<blocks, threads>>>(rowsize,colsize,
            thrust::raw_pointer_cast(rho.data()),
            thrust::raw_pointer_cast(Vo_rho_gpu.data()),
            thrust::raw_pointer_cast(Vx_rho_gpu.data()),
            thrust::raw_pointer_cast(rho2.data()),
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dup.data()),
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->ddown.data()),
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dposi.data()),
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dnu.data()),
            this->Bath_GPU->BathInfos_GPU[bath]->jsize,
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dphi_scale.data()),
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dtheta_scale.data()),
            this->Bath_GPU->BathInfos_GPU[bath]->dtheta0_o,
            thrust::raw_pointer_cast(this->Bath_GPU->BathInfos_GPU[bath]->dthetan_x.data()));


    }

    Scal_gpu<R>(cublashandle,rho2,right);

    
}


template <typename R>
void time_dev_gpu<R>::developT(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2){
    LOG_FUNCTION_CALL();

    if(Tdev==Timedev_Type::RK4LS){
        std::vector<R> c_beta={1.0/3.0,3.0/4.0,2.0/3.0,1.0/4.0};
        rho2=rho;
        OneStep->RK_1step_gpu(rho,rho2,0.0,dt_D);
        Axpy_gpu<R>(cublashandle,rho,rho2,c_beta[0]);
        OneStep->RK_1step_gpu(rho,rho2,-1.0,dt_D);
        Axpy_gpu<R>(cublashandle,rho,rho2,c_beta[1]);
        OneStep->RK_1step_gpu(rho,rho2,-1.0,dt_D);
        Axpy_gpu<R>(cublashandle,rho,rho2,c_beta[2]);
        OneStep->RK_1step_gpu(rho,rho2,-1.0,dt_D);
        Axpy_gpu<R>(cublashandle,rho,rho2,c_beta[3]);
        
    }
    if(Tdev==Timedev_Type::RK4C){

        
    }



}


/////////////////////////Pulse////////////////////////////


template <typename R>
class Gpu_pulse{
    public:

    std::unique_ptr<Oprator_GPU<R>> Pump_GPU=nullptr;
    cublasHandle_t cublashandle=nullptr;
    cusparseHandle_t cusparsehandle=nullptr;

    virtual void pulse_Interaction(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2)=0;


    template <typename CPUEigenMatType,typename R2>
    Gpu_pulse(const Oprator_CPU<CPUEigenMatType,R2> &Pump,const int Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):
    cublashandle(cublashandle_ext),cusparsehandle(cusparsehandle_ext){
        LOG_FUNCTION_CALL();
        Pump_GPU=std::make_unique<Oprator_GPU<R>>(Pump,Nh,cublashandle,cusparsehandle);

    }

    ~Gpu_pulse()=default;

    Gpu_pulse(const Gpu_pulse&) = delete;
    Gpu_pulse& operator=(const Gpu_pulse&) = delete;
    Gpu_pulse(Gpu_pulse&&) = delete;
    Gpu_pulse& operator=(Gpu_pulse&&) = delete;

};

template <typename R>
class Gpu_Impulse_Direct: public Gpu_pulse<R>{
    public:

    template <typename CPUEigenMatType,typename R2>
    Gpu_Impulse_Direct(const Oprator_CPU<CPUEigenMatType,R2> &Pump,const int Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):Gpu_pulse<R>(Pump,Nh,cublashandle_ext,cusparsehandle_ext){}
    void pulse_Interaction(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2) override {
        LOG_FUNCTION_CALL();
        this->Pump_GPU->Mult_Operator_Assign(rho,rho2);
    };
    Gpu_Impulse_Direct(const Gpu_Impulse_Direct&) = delete;
    Gpu_Impulse_Direct& operator=(const Gpu_Impulse_Direct&) = delete;
    Gpu_Impulse_Direct(Gpu_Impulse_Direct&&) = delete;
    Gpu_Impulse_Direct& operator=(Gpu_Impulse_Direct&&) = delete;
};



template <typename R>
class Gpu_Impulse_EXP: public Gpu_pulse<R>{
    public:

    template <typename CPUEigenMatType,typename R2>
    Gpu_Impulse_EXP(const Oprator_CPU<CPUEigenMatType,R2> &Pump,const R Pulse_Square,const int Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):Gpu_pulse<R>(Pump,Nh,cublashandle_ext,cusparsehandle_ext){}
    void pulse_Interaction(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2) override {
        LOG_FUNCTION_CALL();

    };
    Gpu_Impulse_EXP(const Gpu_Impulse_EXP&) = delete;
    Gpu_Impulse_EXP& operator=(const Gpu_Impulse_EXP&) = delete;
    Gpu_Impulse_EXP(Gpu_Impulse_EXP&&) = delete;
    Gpu_Impulse_EXP& operator=(Gpu_Impulse_EXP&&) = delete;
};




template <typename R>
class Gpu_pulse_FULL: public Gpu_pulse<R>{
    std::function<double(double)> func;
    public:

    template <typename CPUEigenMatType,typename R2>
    Gpu_pulse_FULL(const Oprator_CPU<CPUEigenMatType,R2> &Hamilton,const Oprator_CPU<CPUEigenMatType,R2> &Pump,
        const std::shared_ptr<Heom_engine_params> &Enginepara,const R Pulse_Square,std::function<double(double)> f,
        const double begin,const double fin,const int Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):func(f),Gpu_pulse<R>(Pump,Nh,cublashandle_ext,cusparsehandle_ext){}
    void pulse_Interaction(thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho2) override {
        LOG_FUNCTION_CALL();
    };
    Gpu_pulse_FULL(const Gpu_pulse_FULL&) = delete;
    Gpu_pulse_FULL& operator=(const Gpu_pulse_FULL&) = delete;
    Gpu_pulse_FULL(Gpu_pulse_FULL&&) = delete;
    Gpu_pulse_FULL& operator=(Gpu_pulse_FULL&&) = delete;
};



