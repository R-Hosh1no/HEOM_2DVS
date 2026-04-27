#pragma once
#include "Logger.h"
#include <memory>
#include <omp.h>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>
#include "defines_heom_engine.hpp"
#include <iostream>
#include <functional>


template<typename EigenMatType, typename R>
class Oprator_CPU;

template<typename EigenMatType, typename R>
class Hierarchy_Bath;


template <typename EigenMatType,typename R>
class Cpu_1step{
    public:
    int Modes;
    EigenMatType Vx_rho;
    EigenMatType Vo_rho;
    Oprator_CPU<EigenMatType,R> Hamilton_;
    Hierarchy_Bath<EigenMatType,R> Bath_;
    void RK_1step(EigenMatType &rho,EigenMatType &rho2,const R left,const R right);

    Cpu_1step()=default;
    Cpu_1step(const Oprator_CPU<EigenMatType,R> &Hamilton,const Hierarchy_Bath<EigenMatType,R> &Bath,const std::shared_ptr<Heom_engine_params> &Enginepara)
    :Hamilton_(Hamilton),Bath_(Bath){


        Modes=Enginepara->Modes;
        Vx_rho = EigenMatType::Zero(Enginepara->vecsize_pow2, Bath.Nh);
        Vo_rho = EigenMatType::Zero(Enginepara->vecsize_pow2, Bath.Nh);

    }

    ~Cpu_1step()=default;

};


template <typename EigenMatType,typename R>
class time_dev_cpu{
    R dt_D;
    std::unique_ptr<Cpu_1step<EigenMatType,R>> OneStep=nullptr;
    Timedev_Type Tdev;

    public:
    time_dev_cpu(){}

    time_dev_cpu(const Oprator_CPU<EigenMatType,R> &Hamilton,const Hierarchy_Bath<EigenMatType,R> &Bath,const std::shared_ptr<Heom_engine_params> &Enginepara){
        dt_D=Enginepara->dt_nonD;
        Tdev=Enginepara->Tdevtype;

        OneStep=std::make_unique<Cpu_1step<EigenMatType,R>>(Hamilton,Bath,Enginepara);


    }

    void developT(EigenMatType &rho,EigenMatType &rho2);

};



/////////////////////////////////////////////////////////////////////////




template <typename EigenMatType, typename R>
void Cpu_1step<EigenMatType,R>::RK_1step(EigenMatType &rho,EigenMatType &rho2,const R left,const R right){
    LOG_FUNCTION_CALL();
    if(right==0)throw std::runtime_error("Error : RK right constant as right equal 0, may cause div(0).");
    
    //Hx
    rho2*=left/right;
    rho2 += this->Hamilton_.Mult_Operator(rho);

            for(int bath=0;bath<this->Bath_.BathInfos.size();bath++){
               

                     //Vo
                    this->Vo_rho=this->Bath_.BathInfos[bath].Mult_AntiComm_Operator(rho);
                    //Vx
                    this->Vx_rho=this->Bath_.BathInfos[bath].Mult_Comm_Operator(rho);

                    if(!Bath_.BathInfos[bath].Is_gzi_xx_zero)rho2+=this->Bath_.BathInfos[bath].gzi_xx*this->Bath_.BathInfos[bath].Mult_Comm_Operator(this->Vx_rho);

                    #pragma omp parallel for schedule(static)
                    for(int ado=0;ado<this->Bath_.Nh;ado++){

                        rho2.col(ado) += -static_cast<R>(this->Bath_.BathInfos[bath].posi[ado][0])*this->Bath_.BathInfos[bath].nu[0]*rho.col(ado);

                        //j0
                        if(this->Bath_.BathInfos[bath].up[ado][0]!=-1)rho2.col(ado) += this->Bath_.BathInfos[bath].phi_scale[ado][0] * this->Vx_rho.col(this->Bath_.BathInfos[bath].up[ado][0]);
                        if(this->Bath_.BathInfos[bath].down[ado][0]!=-1)rho2.col(ado) += this->Bath_.BathInfos[bath].theta_scale[ado][0]*(
                                        this->Bath_.BathInfos[bath].thetan_x[0] * this->Vx_rho.col(this->Bath_.BathInfos[bath].down[ado][0])
                                      + this->Bath_.BathInfos[bath].theta0_o *  this->Vo_rho.col(this->Bath_.BathInfos[bath].down[ado][0]) 
                                    );

                    
                    //j1,2,3...
                        for(int j=1;j<this->Bath_.BathInfos[bath].jsize;j++){
                        rho2.col(ado) += -static_cast<R>(this->Bath_.BathInfos[bath].posi[ado][j])*this->Bath_.BathInfos[bath].nu[j]*rho.col(ado);

                        
                        if(this->Bath_.BathInfos[bath].up[ado][j]!=-1)rho2.col(ado) += this->Bath_.BathInfos[bath].phi_scale[ado][j] * this->Vx_rho.col(this->Bath_.BathInfos[bath].up[ado][j]);
                        if(this->Bath_.BathInfos[bath].down[ado][j]!=-1)rho2.col(ado) += this->Bath_.BathInfos[bath].theta_scale[ado][j]*(
                                        this->Bath_.BathInfos[bath].thetan_x[j] * this->Vx_rho.col(this->Bath_.BathInfos[bath].down[ado][j]) 
                                    );
                        }
                    }
 
                
            }

    rho2*=right;
        
    
    
}


template <typename EigenMatType, typename R>
void time_dev_cpu<EigenMatType,R>::developT(EigenMatType &rho,EigenMatType &rho2){
    LOG_FUNCTION_CALL();

    if(Tdev==Timedev_Type::RK4LS){
        std::vector<R> c_beta={1.0/3.0,3.0/4.0,2.0/3.0,1.0/4.0};
        rho2=rho;
        OneStep->RK_1step(rho,rho2,0.0,dt_D);
        rho=rho2*c_beta[0]+rho;
        OneStep->RK_1step(rho,rho2,-1.0,dt_D);
        rho=rho2*c_beta[1]+rho;
        OneStep->RK_1step(rho,rho2,-1.0,dt_D);
        rho=rho2*c_beta[2]+rho;
        OneStep->RK_1step(rho,rho2,-1.0,dt_D);
        rho=rho2*c_beta[3]+rho;

    }
    if(Tdev==Timedev_Type::RK4C){

        
    }


}


/////////////////////////Pulse////////////////////////////


template <typename EigenMatType,typename R>
class Cpu_pulse{
    public:
    Oprator_CPU<EigenMatType,R> Pump_;

    virtual void pulse_Interaction(EigenMatType &rho,EigenMatType &rho2)=0;

    Cpu_pulse()=default;
    Cpu_pulse(const Oprator_CPU<EigenMatType,R> &Pump)
    :Pump_(Pump){
        LOG_FUNCTION_CALL();


    }

    ~Cpu_pulse()=default;

};

template <typename EigenMatType,typename R>
class Cpu_Impulse_Direct: public Cpu_pulse<EigenMatType,R>{
    public:
    Cpu_Impulse_Direct(const Oprator_CPU<EigenMatType,R> &Pump):Cpu_pulse<EigenMatType,R>(Pump){}
    void pulse_Interaction(EigenMatType &rho,EigenMatType &rho2) override {
        LOG_FUNCTION_CALL();
        rho2 = this->Pump_.Mult_Operator(rho);
    };
};



template <typename EigenMatType,typename R>
class Cpu_Impulse_EXP: public Cpu_pulse<EigenMatType,R>{
    public:
    Cpu_Impulse_EXP(const Oprator_CPU<EigenMatType,R> &Pump,const R Pulse_Square):Cpu_pulse<EigenMatType,R>(Pump){}
    void pulse_Interaction(EigenMatType &rho,EigenMatType &rho2) override {
        LOG_FUNCTION_CALL();

    };
};




template <typename EigenMatType,typename R>
class Cpu_pulse_FULL: public Cpu_pulse<EigenMatType,R>{
    std::function<double(double)> func;
    public:
    Cpu_pulse_FULL(const Oprator_CPU<EigenMatType,R> &Hamilton,const Oprator_CPU<EigenMatType,R> &Pump,
        const std::shared_ptr<Heom_engine_params> &Enginepara,const R Pulse_Square,std::function<double(double)> f,
        const double begin,const double fin):func(f),Cpu_pulse<EigenMatType,R>(Pump){}
    void pulse_Interaction(EigenMatType &rho,EigenMatType &rho2) override {
        LOG_FUNCTION_CALL();
    };
};



