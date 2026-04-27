#pragma once
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Sparse>
#include <eigen3/unsupported/Eigen/KroneckerProduct>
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





template <typename EigenMatType,typename R>
class Oprator_CPU{
    

    public:
    int Mat_group_size;
    long fullmatsize;
    Opr_Type OprType;
    Matrix_Format Matform;

    std::complex<R> OprConst;

    
    //Dense
    EigenMatType DenseH;
    //Sparse
    Eigen::SparseMatrix<std::complex<R>> SparseH;


    EigenMatType H;

    mutable EigenMatType resmat;//

    public:
    Oprator_CPU(){}

     template<typename R2 = R>
    Oprator_CPU(
        const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
        const std::vector<std::shared_ptr<OperatorWrapper>>& Hamiltonian,
        Matrix_Format t, Opr_Type h,  const std::complex<R2>& OprConst_arg = std::complex<R2>(1.0, 0.0)):Matform(t),OprType(h),
        OprConst(
            static_cast<R>(OprConst_arg.real()),
            static_cast<R>(OprConst_arg.imag())
        ){
        LOG_FUNCTION_CALL();
        
        double eps;
        if constexpr (std::is_same_v<R, float>) eps=1.0e-6;
        else if constexpr (std::is_same_v<R, double>) eps=1.0e-12;

        Mat_group_size=Enginepara_arg->Modes;
        fullmatsize=Enginepara_arg->vecsize;

        //std::cout << OprConst <<std::endl;


        resmat=EigenMatType::Zero(Enginepara_arg->vecsize_pow2,1);
        
        EigenMatType H0=EigenMatType::Zero(fullmatsize,fullmatsize);
        for(int i=0;i<Hamiltonian.size();i++){
        H0+=make_Opr(fullmatsize,Mat_group_size,Hamiltonian[i]);
        }
        H=H0;

        //std::cout << "H  " << std::endl;
        //std::cout << H << std::endl;

        //(B^T * A)vec(X)=vec(AXB) where "*" is kroneker product operator

        if(OprType==Opr_Type::Unitary){

            DenseH=Eigen::kroneckerProduct((H0.adjoint()).transpose(),H0);
                
            DenseH=OprConst*DenseH;

            //std::cout << DenseH << std::endl;

                if(Matform==Matrix_Format::SPARSE){
                    SparseH = DenseH.sparseView(eps);
                    DenseH=EigenMatType::Zero(1,1);
                }


        }

        if(OprType==Opr_Type::Left){

            DenseH=Eigen::kroneckerProduct(EigenMatType::Identity(fullmatsize,fullmatsize),H0);
                
            DenseH=OprConst*DenseH;

            //std::cout << DenseH << std::endl;

                if(Matform==Matrix_Format::SPARSE){
                    SparseH = DenseH.sparseView(eps);
                    DenseH=EigenMatType::Zero(1,1);
                }


        }

        ////////////////////////

        if(OprType==Opr_Type::Right){

            DenseH=Eigen::kroneckerProduct(H0.transpose(),EigenMatType::Identity(fullmatsize,fullmatsize));

                DenseH=OprConst*DenseH;

                //std::cout << DenseH << std::endl;

                if(Matform==Matrix_Format::SPARSE){
                    SparseH = DenseH.sparseView(eps);
                    DenseH=EigenMatType::Zero(1,1);
                }


        }

        ////////////////////////

        if(OprType==Opr_Type::Hyper){

            DenseH=Eigen::kroneckerProduct(EigenMatType::Identity(fullmatsize,fullmatsize),H0)
                -Eigen::kroneckerProduct(H0.transpose(),EigenMatType::Identity(fullmatsize,fullmatsize));

                DenseH=OprConst*DenseH;

                //std::cout << DenseH << std::endl;


                if(Matform==Matrix_Format::SPARSE){
                    SparseH = DenseH.sparseView(eps);
                    DenseH=EigenMatType::Zero(1,1);
                }

        }


    }

    void Operator_inquiry(Opr_Type inputOprType){
        LOG_FUNCTION_CALL();
        if(inputOprType!=OprType)throw std::runtime_error(
            "HEOM Engine Error: Operator_inquiry has been called. OperatorType is different in expected."
        );


    }

    EigenMatType Mult_Operator(const EigenMatType &rho_arg)const {

        if(Matform==Matrix_Format::SPARSE)return SparseH*rho_arg;
        else if(Matform==Matrix_Format::DENSE) return DenseH*rho_arg;

    }

    EigenMatType make_Opr(const int fullmatsize,const int Mat_group_size,
        const std::shared_ptr<OperatorWrapper>& Hamiltonian_i){
            LOG_FUNCTION_CALL();

        EigenMatType H0;
        H0=EigenMatType::Zero(fullmatsize,fullmatsize);

            Eigen_Dense<EigenMatType> Emat;
            EigenMatType V0;
            EigenMatType V;
            Emat=Eigen_Dense<EigenMatType>(Hamiltonian_i->MatHs[0]);
            V=Emat.DenseMat;

            for(int j=1;j<Mat_group_size;j++){    
                Emat=Eigen_Dense<EigenMatType>(Hamiltonian_i->MatHs[j]);
                V0=Eigen::kroneckerProduct(V,Emat.DenseMat);
                V=V0;
            }

            H0+=V;


            return H0;

    }

};




/////////////////////////////ADO Connection/////////////////////

template <typename EigenMatType,typename R>
struct Bath_Info_H{
    std::complex<R> phi_x;
    std::complex<R> theta0_o;
    std::vector<std::complex<R>> thetan_x;
    bool Is_gzi_xx_zero;
    std::complex<R> gzi_xx;
    int jsize;
    std::vector<std::complex<R>> nu;
    int max_level_bath;


    int Vgroup;
    Matrix_Format Matform;
    //Dense
    EigenMatType Dense_CommV;
    EigenMatType Dense_AntiCommV;
    //Sparse
    Eigen::SparseMatrix<std::complex<R>> Sparse_CommV;
    Eigen::SparseMatrix<std::complex<R>> Sparse_AntiCommV;

    //////
    std::vector<std::vector<int>> up={};
    std::vector<std::vector<int>> down={};
    std::vector<std::vector<R>> posi={};

    std::vector<R> absCk={};

    std::vector<std::vector<R>> phi_scale={};
    std::vector<std::vector<R>> theta_scale={};



    Bath_Info_H(
        const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
        const std::shared_ptr<BathWrapper>& Bath_func,
        Matrix_Format t):Matform(t){
        LOG_FUNCTION_CALL();

        double eps;
        if constexpr (std::is_same_v<R, float>) eps=1.0e-6;
        else if constexpr (std::is_same_v<R, double>) eps=1.0e-12;

        max_level_bath = Bath_func->max_level_bath;
        int Mat_group_size=Enginepara_arg->Modes;
        long fullmatsize=Enginepara_arg->vecsize;


            jsize=Bath_func->Theta_cn.size();
                for(int i=0;i<jsize;i++){
                    thetan_x.push_back(static_cast<std::complex<R>>(Bath_func->Theta_cn[i]));
                }

            
            
            phi_x=static_cast<std::complex<R>>(Bath_func->Phi);
            theta0_o=static_cast<std::complex<R>>(Bath_func->Theta_r0);
            
            
            for(int i=0;i<jsize;i++){
                if(i==0)absCk.push_back(std::abs(theta0_o+thetan_x[i]));
                else absCk.push_back(std::abs(thetan_x[i]));
            }
            
            Is_gzi_xx_zero=(std::abs(Bath_func->Gzi_xx)<1.0e-12)?true:false;
            gzi_xx=static_cast<std::complex<R>>(Bath_func->Gzi_xx);
            


            std::vector<std::complex<R>> nu0;
            nu0.reserve(Bath_func->nu.size());
            for (auto& v : Bath_func->nu)nu0.push_back(static_cast<std::complex<R>>(v));



            nu=nu0;
        

        ///////////////////////////////



        EigenMatType H0;
        H0=EigenMatType::Zero(fullmatsize,fullmatsize);
        
    for(int i=0;i<Bath_func->MatV.size();i++){
        std::vector<Eigen_Dense<EigenMatType>> Eigen_V_mats;
        
        for(int j=0;j<Mat_group_size;j++)Eigen_V_mats.push_back(Eigen_Dense<EigenMatType>(Bath_func->MatV[i]->MatHs[j]));






            EigenMatType V0;
            EigenMatType V;
            V=Eigen_V_mats[0].DenseMat;

            for(int j=1;j<Mat_group_size;j++){
                V0=Eigen::kroneckerProduct(V,Eigen_V_mats[j].DenseMat);
                V=V0;
                
            }


            H0+=V;
        }



        //(B^T * A)vec(X)=vec(AXB) where "*" is kroneker product operator

        EigenMatType Dense_V0;

            //Comm
            Dense_V0=
                Eigen::kroneckerProduct(EigenMatType::Identity(fullmatsize,fullmatsize),H0)
                -Eigen::kroneckerProduct(H0.transpose(),EigenMatType::Identity(fullmatsize,fullmatsize));

                Dense_V0=-std::complex<R>(0.0,1.0)*Dense_V0;

                


                Dense_CommV=Dense_V0;


                if(Matform==Matrix_Format::SPARSE){
                    Sparse_CommV=Dense_CommV.sparseView(eps);
                    Dense_CommV=EigenMatType::Zero(1,1);
                }
            

            //Anti-Comm
                Dense_V0=
                Eigen::kroneckerProduct(EigenMatType::Identity(fullmatsize,fullmatsize),H0)
                +Eigen::kroneckerProduct(H0.transpose(),EigenMatType::Identity(fullmatsize,fullmatsize));

                Dense_V0=-std::complex<R>(0.0,1.0)*Dense_V0;

                Dense_AntiCommV=Dense_V0;


                if(Matform==Matrix_Format::SPARSE){
                    Sparse_AntiCommV=Dense_AntiCommV.sparseView(eps);
                    Dense_AntiCommV=EigenMatType::Zero(1,1);
                }



            
    


    }

    EigenMatType Mult_Comm_Operator(const EigenMatType &rho_arg)const {

        if(Matform==Matrix_Format::SPARSE)return Sparse_CommV*rho_arg;
        else if(Matform==Matrix_Format::DENSE) return Dense_CommV*rho_arg;

    }

    EigenMatType Mult_AntiComm_Operator(const EigenMatType &rho_arg)const {

        if(Matform==Matrix_Format::SPARSE)return Sparse_AntiCommV*rho_arg;
        else if(Matform==Matrix_Format::DENSE) return Dense_AntiCommV*rho_arg;

    }



    void attach_topology(int start_num_mode,std::vector<std::vector<int>> &up_arg,std::vector<std::vector<int>> &down_arg,std::vector<std::vector<int>> &posi_arg){
        LOG_FUNCTION_CALL();
        up.resize(up_arg.size());
        down.resize(down_arg.size());
        posi.resize(posi_arg.size());
        phi_scale.resize(posi_arg.size());
        theta_scale.resize(posi_arg.size());
        for(int i=0;i<up_arg.size();i++){//ADOs
            up[i].resize(jsize);
            down[i].resize(jsize);
            posi[i].resize(jsize);
            phi_scale[i].resize(jsize);
            theta_scale[i].resize(jsize);

                for(int k=0;k<jsize;k++){
                up[i][k]=up_arg[i][start_num_mode+k];
                down[i][k]=down_arg[i][start_num_mode+k];
                posi[i][k]= static_cast<R>(posi_arg[i][start_num_mode+k]);
                
                }

            for(int k=0;k<jsize;k++){
                phi_scale[i][k]=std::sqrt((posi[i][k]+1.0)*absCk[k]);
                theta_scale[i][k]=std::sqrt(posi[i][k]/absCk[k]);
            

                
            }

    }

    }


};

template <typename EigenMatType, typename R>
class Hierarchy_Bath {
public:
    std::vector<std::vector<int>> up;
    std::vector<std::vector<int>> down;
    std::vector<std::vector<int>> posi;
    int Nh = 0;

    std::vector<Bath_Info_H<EigenMatType,R>> BathInfos;

    Hierarchy_Bath() {}

    Hierarchy_Bath(
                   const std::shared_ptr<Heom_engine_params> &Enginepara_arg,
                   const std::shared_ptr<Heom_bath_params> &Bathpara_arg,
                   const std::vector<std::shared_ptr<BathWrapper>>& baths,
                   Matrix_Format t)
    {
        LOG_FUNCTION_CALL();

        int dims = baths.size();
        for(int j=0; j<dims; j++){
            BathInfos.emplace_back(Enginepara_arg, baths[j], t);
        }

        int jsum=0;
        for(int i=0;i<dims;i++) jsum += BathInfos[i].jsize;

        ////////////////////////////////
        if(Bathpara_arg->ADOConstructionType==ADO_Construction_Type::Maxlevel)max_level_search(jsum,dims,Bathpara_arg->max_level);
        if(Bathpara_arg->ADOConstructionType==ADO_Construction_Type::Tolerance)Tolerance_search(jsum,dims,Bathpara_arg->Tolerance_Constant);

        

        // --- up/down を構成 ---
        int N = posi.size();
        up.assign(N, std::vector<int>(jsum, -1));
        down.assign(N, std::vector<int>(jsum, -1));

        std::map<std::vector<int>, int> mp_index;
        for(int i=0;i<N;i++){
            mp_index[posi[i]] = i;
        }

        for(int i=0;i<N;i++){
            auto cur = posi[i];
            for(int j=0;j<jsum;j++){
                auto temp = cur;
                temp[j]++;
                if(mp_index.count(temp))
                    up[i][j] = mp_index[temp];

                temp[j] = cur[j] - 1;
                if(temp[j] >= 0 && mp_index.count(temp))
                    down[i][j] = mp_index[temp];
            }
        }

        Nh = posi.size();

        int jnumstart=0;
        for(int i=0;i<BathInfos.size(); ++i){
            BathInfos[i].attach_topology(jnumstart,up,down,posi);
            jnumstart += BathInfos[i].jsize;
        }

        std::cout << "Number of hierarchy = " << Nh << std::endl;
    }

private:
    void max_level_search(const int jsum,const int dims,const int maxlevel){
        // 初期状態（0,0,0,0, ...）
        std::vector<int> start(jsum, 0);

        // BFS 用
        std::queue<std::vector<int>> Que;
        std::set<std::vector<int>> visited;

        Que.push(start);
        visited.insert(start);

        // ---- BFS開始 ----
        while(!Que.empty()){
            auto cur = Que.front();
            Que.pop();

            int jbase=0;
            int sumlevel = std::accumulate(cur.begin(), cur.end(), 0);
            if(sumlevel > maxlevel) continue;

            bool refused_by_sumlevel_bath=false;
            for(int i=0;i<dims;i++){
                int sumlevel_bath = std::accumulate(cur.begin()+jbase,cur.begin()+jbase+BathInfos[i].jsize, 0);
                if(sumlevel_bath>BathInfos[i].max_level_bath)refused_by_sumlevel_bath=true; break;
                jbase+=BathInfos[i].jsize;
            }
            if(refused_by_sumlevel_bath)continue;

            

            posi.push_back(cur);

            jbase=0;
            for(int i=0;i<dims;i++){

                for(int j=0; j<BathInfos[i].jsize; j++){
                    // +1 方向
                    auto up_ = cur;
                    up_[j+jbase]++;
                    int s1 = std::accumulate(up_.begin(), up_.end(), 0);
                    int s2 = std::accumulate(up_.begin()+jbase,up_.begin()+jbase+BathInfos[i].jsize, 0);
                    if((s2 <= BathInfos[i].max_level_bath)&&(s1 <= maxlevel) && !visited.count(up_)){
                        visited.insert(up_);
                        Que.push(up_);
                    }

                    // -1方向 (0以下にはしない) 
                    if(cur[j+jbase] > 0){
                        auto down_ = cur;
                        down_[j+jbase]--;
                        if(!visited.count(down_)){
                            visited.insert(down_);
                            Que.push(down_);
                        }
                    }
                }
                jbase+=BathInfos[i].jsize;

            }

            


        }
    }


    void Tolerance_search(const int jsum,const int dims,const double Tolerance_constant){
        // 初期状態（0,0,0,0, ...）
        std::vector<int> start(jsum, 0);

        // BFS 用
        std::queue<std::vector<int>> Que;
        std::set<std::vector<int>> visited;

        Que.push(start);
        visited.insert(start);

        // ---- BFS開始 ----
        while(!Que.empty()){
            auto cur = Que.front();
            Que.pop();

            int jbase=0;
            int sumgamma = std::accumulate(cur.begin(), cur.end(), 0);
            double deltaN=1;
            double Tolerance;


            for(int i=0;i<dims;i++){
                for(int j=0; j<BathInfos[i].jsize; j++){
                    deltaN*=1.0/std::pow(Factorial(cur[j+jbase]),0.05)*std::pow(std::abs(BathInfos[i].thetan_x[j])/std::abs(BathInfos[i].nu[j]),cur[j+jbase]);

                }
                jbase+=BathInfos[i].jsize;
            }

            if(sumgamma!=0)Tolerance=deltaN/sumgamma;
            else Tolerance=Tolerance_constant+1.0;

            if(Tolerance<=Tolerance_constant)continue;


            jbase=0;
            bool refused_by_sumlevel_bath=false;
            for(int i=0;i<dims;i++){
                int sumlevel_bath = std::accumulate(cur.begin()+jbase,cur.begin()+jbase+BathInfos[i].jsize, 0);
                if(sumlevel_bath>BathInfos[i].max_level_bath)refused_by_sumlevel_bath=true; break;
                jbase+=BathInfos[i].jsize;
            }
            if(refused_by_sumlevel_bath)continue;

            

            posi.push_back(cur);

            jbase=0;
            for(int i=0;i<dims;i++){

                for(int j=0; j<BathInfos[i].jsize; j++){
                    // +1 方向
                    auto up_ = cur;
                    up_[j+jbase]++;
                    int s1 = std::accumulate(up_.begin(), up_.end(), 0);
                    int s2 = std::accumulate(up_.begin()+jbase,up_.begin()+jbase+BathInfos[i].jsize, 0);
                    if((s2 <= BathInfos[i].max_level_bath)&&(Tolerance>Tolerance_constant) && !visited.count(up_)){
                        visited.insert(up_);
                        Que.push(up_);
                    }

                    // -1方向 (0以下にはしない) 
                    if(cur[j+jbase] > 0){
                        auto down_ = cur;
                        down_[j+jbase]--;
                        if(!visited.count(down_)){
                            visited.insert(down_);
                            Que.push(down_);
                        }
                    }
                }
                jbase+=BathInfos[i].jsize;

            }

            


        }


    }


    private:
    double Factorial(int n){
    double a;
    a=1.0;
    if(n==0)return a;
    for(int i=1;i<n+1;i++)a*=double(i);
    return a;
    }
};

