#pragma once
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <memory>
#include "Logger.h"
#include <iostream>
#include <fstream>
#include <string>
#include <complex>
#include <cmath>


namespace fs = std::filesystem;

template<typename EigenMatType, typename R>
class Oprator_CPU;

// ----- real number -----
//1 Success 0:failed
template <typename R>
inline bool IsNotDetectNaNInf(R scalarnum){
    bool ok = true;

    if (std::isnan(scalarnum)) {
        std::cout << "NaN detected.\n";
        ok = false;
    }
    if (std::isinf(scalarnum)) {
        std::cout << "Inf detected.\n";
        ok = false;
    }
    return ok;
}

// ----- complex number -----
//1 Success 0:failed
template <typename R>
inline bool IsNotDetectNaNInf(std::complex<R> scalarnum){
    bool ok = true;

    if (std::isnan(scalarnum.real()) || std::isnan(scalarnum.imag())) {
        std::cout << "NaN detected.\n";
        ok = false;
    }
    if (std::isinf(scalarnum.real()) || std::isinf(scalarnum.imag())) {
        std::cout << "Inf detected.\n";
        ok = false;
    }
    return ok;
}

// ----- stability check -----
template <typename R>
bool IsNotUnstable(R SUM,double eps=0.1){
    if((SUM < 1.0 - eps) || (SUM > 1.0 + eps)){
        std::cout << "Unstable!\n"; 
        return false;
    }
    return true;
}


template <typename EigenMatType,typename R>
inline bool pop_cpu(Oprator_CPU<EigenMatType,R> &Hamilton_,bool IsdisplayCLI,int currentstep,int maxstep
        ,const EigenMatType &rho,EigenMatType &Rho_Opr){
        LOG_FUNCTION_CALL();
        double SUM=0;
        double ESUM=0;
        double S;
        long vecsize=Hamilton_.H.cols();

        if(IsdisplayCLI)std::cout << "pop = [";
        for(long i=0;i<vecsize;i++){    
            S=static_cast<double>(std::real(rho.coeff(i+vecsize*i,0)));
            SUM+=S;
            ESUM+=static_cast<double>(std::real(Rho_Opr.coeff(i+vecsize*i,0)));
            if(IsdisplayCLI)std::cout << S <<" ";
        }
        if(IsdisplayCLI)std::cout << "]"<<std::endl;
        if(IsdisplayCLI){
        std::cout << currentstep<<"/"<<maxstep<<"        pop      "<<"  ESUM "<< std::endl;
        std::cout << SUM<< "  "<<ESUM<< std::endl;
        }


    return IsNotDetectNaNInf(SUM)&&IsNotUnstable(SUM);
}

template <typename EigenMatType,typename R>
inline bool Probe_Tr(const int currentstep,std::vector<std::complex<double>> &R1,const std::shared_ptr<Heom_engine_params> &Enginepara_arg,const EigenMatType &rho_probe){
            LOG_FUNCTION_CALL();
    
        std::complex<double> RSUM=0;
        long vecsize=Enginepara_arg->vecsize;


        for(long i=0;i<vecsize;i++){    
            RSUM+=rho_probe.coeff(i+vecsize*i,0);
        }

        R1[currentstep]+=RSUM;


    return IsNotDetectNaNInf(RSUM);
}