#pragma once
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Dense>
#include <memory>
#include "Logger.h"
#include "calc_type_inline.h"
#include "defines_heom_engine.hpp"
#include "defines_pulse.hpp"
#include "heom_engine_cpu_classes.hpp"
#include "timedev_gpu.cuh"
#include "hdf5_Utils.hpp"
#include "export_pulse_treegpu.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <complex>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/complex.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include "timedev_gpu.cuh"
#include "transporter_eigen_thrust.cuh"

namespace fs = std::filesystem;

template<typename EigenMatType, typename R>
class Oprator_CPU;


template< typename R>
class time_dev_gpu;





template <typename EigenMatType,typename R>
class Calc_Typegpu{
    protected:

    
    EigenMatType rho;

    thrust::device_vector<thrust::complex<R>> rho_gpu;
    thrust::device_vector<thrust::complex<R>> rho2_gpu;
    std::shared_ptr<Heom_engine_params> Enginepara_;

    int Nh;
    public:

    Calc_Typegpu(const std::shared_ptr<Heom_engine_params> &Enginepara,const Hierarchy_Bath<EigenMatType,R> &bath)
    :Enginepara_(Enginepara){
        LOG_FUNCTION_CALL();
        Nh=bath.Nh;
        
        rho_gpu.resize(Enginepara->vecsize_pow2*bath.Nh);
        rho2_gpu.resize(Enginepara->vecsize_pow2*bath.Nh);
        rho=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,bath.Nh);

        
    }
    virtual ~Calc_Typegpu() = default;
    virtual bool Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev)=0;




    void thrust_vec_cut_ADO0(const thrust::device_vector<thrust::complex<R>> &rho,thrust::device_vector<thrust::complex<R>> &rho_cut){
        const size_t vecsize_pow2 = this->Enginepara_->vecsize_pow2;

        if (rho_cut.size() != vecsize_pow2)rho_cut.resize(vecsize_pow2);

        thrust::copy_n(rho.begin(),vecsize_pow2,rho_cut.begin());
    }
};

template <typename EigenMatType,typename R>
class Equilibrationgpu : public Calc_Typegpu<EigenMatType,R>{
    Oprator_CPU<EigenMatType,R> Hamilton_;
    std::shared_ptr<Equilibration_params> Equipara_;
    std::unique_ptr<Gpu_pulse<R>> HamiltonClass=nullptr;
    public:
    Equilibrationgpu(const Oprator_CPU<EigenMatType,R> &Hamilton,const std::shared_ptr<Heom_engine_params> &Enginepara,std::shared_ptr<Equilibration_params> & Equipara,const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext);
    bool Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev) override;
    void Equilibration_err_gpu(int current_step);

};




/////////////////////////////equilibration/////////////////////////////////



template <typename EigenMatType, typename R>
Equilibrationgpu<EigenMatType,R>::Equilibrationgpu(const Oprator_CPU<EigenMatType,R> &Hamilton,const std::shared_ptr<Heom_engine_params> &Enginepara,std::shared_ptr<Equilibration_params> &Equipara,const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext)
    :Hamilton_(Hamilton),Equipara_(Equipara),Calc_Typegpu<EigenMatType,R>(Enginepara,bath){
    LOG_FUNCTION_CALL();


        

        long vecsize=Enginepara->vecsize;

        double Z=0;
        for(int i=0;i<vecsize;i++)Z+=std::exp(-Enginepara->bhw*std::real(Hamilton_.H.coeff(i,i)));

        for(int i=0;i<vecsize;i++)this->rho.coeffRef(i+Enginepara->vecsize*i,0)=std::exp(-Enginepara->bhw*std::real(Hamilton_.H.coeff(i,i)))/Z;

        if(Equipara->Is_ground_only){
            double max_pop=0;
            long maxnum=0;
            for(int i=0;i<vecsize;i++){
                if(max_pop<static_cast<double>(std::real(this->rho.coeff(i+Enginepara->vecsize*i,0))))
                    {max_pop=static_cast<double>(std::real(this->rho.coeff(i+Enginepara->vecsize*i,0))); maxnum=i;}
                
            }

            for(int i=0;i<vecsize;i++){
                if(maxnum==i)this->rho.coeffRef(i+Enginepara->vecsize*i,0)=1.0;
                else this->rho.coeffRef(i+Enginepara->vecsize*i,0)=0.0;
            }
            
        }

        EigentoThrustWrapper(this->rho,this->rho_gpu);//col-maj to col maj

        HamiltonClass=std::make_unique<Gpu_Impulse_Direct<R>>(Hamilton_,1,cublashandle_ext,cusparsehandle_ext);

        

    //Info
    std::string file_path = this->Enginepara_->outputdir+"/Equilibration_Info.txt";
    std::ofstream file(file_path,std::ios::trunc);  

    
    file << "Steps   " << Equipara->steps << "\n";
    file.close();

}

template <typename EigenMatType, typename R>
bool Equilibrationgpu<EigenMatType,R>::Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev){
    LOG_FUNCTION_CALL();
    EigenMatType rho_temp;
    EigenMatType rho_work;

    thrust::device_vector<thrust::complex<R>> rho_temp_gpu;
    thrust::device_vector<thrust::complex<R>> rho_work_gpu;

    rho_temp=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);
    rho_work=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);

    rho_temp_gpu.resize(this->Enginepara_->vecsize_pow2);
    rho_work_gpu.resize(this->Enginepara_->vecsize_pow2);

    for(int step =0;step<this->Equipara_->steps;step++){

        
        if(step%(this->Equipara_->record_duration)==0){

            this->thrust_vec_cut_ADO0(this->rho_gpu,rho_temp_gpu);
            HamiltonClass->pulse_Interaction(rho_temp_gpu,rho_work_gpu);
            ThrusttoEigenWrapper(rho_temp_gpu,rho_temp);
            ThrusttoEigenWrapper(rho_work_gpu,rho_work);

            bool IsdisplayCLI=false;
            if(step%(this->Equipara_->console_duration*this->Equipara_->record_duration)==0)IsdisplayCLI=true;
            if(pop_cpu(this->Hamilton_,IsdisplayCLI,step,this->Equipara_->steps,rho_temp,rho_work)==false){
                Equilibration_err_gpu(step);
                return false;
            }
        }
        TimeDev->developT(this->rho_gpu,this->rho2_gpu);

    }

    if(Equipara_->steps%(this->Equipara_->record_duration)==0){

            this->thrust_vec_cut_ADO0(this->rho_gpu,rho_temp_gpu);
            HamiltonClass->pulse_Interaction(rho_temp_gpu,rho_work_gpu);
            ThrusttoEigenWrapper(rho_temp_gpu,rho_temp);
            ThrusttoEigenWrapper(rho_work_gpu,rho_work);

            bool IsdisplayCLI=false;
            if(Equipara_->steps%(this->Equipara_->console_duration*this->Equipara_->record_duration)==0)IsdisplayCLI=true;
            if(pop_cpu(this->Hamilton_,IsdisplayCLI,Equipara_->steps,this->Equipara_->steps,rho_temp,rho_work)==false){
                Equilibration_err_gpu(Equipara_->steps);
                return false;
            }
    }

    ThrusttoEigenWrapper(this->rho_gpu,this->rho);

    save_to_Equilibration_hdf5<EigenMatType>(this->rho,this->Enginepara_->outputdir);

    return true;
}

template <typename EigenMatType, typename R>
void Equilibrationgpu<EigenMatType,R>::Equilibration_err_gpu(int current_step){
     std::string folderName = "./error_log_json";
    std::string fileName = folderName + "/Equilibration_err.json";

    fs::create_directories(folderName);

    std::ofstream file(fileName,std::ios::trunc);


    file << "{\n"
         << "  \"Error_Step_at\":"<< current_step<<"\n"
         << "}\n";

}





///////////////////////////Pulse Tree///////////////////

template <typename EigenMatType,typename R>
struct Pulse_Info_GPU{

    Oprator_CPU<EigenMatType,R> Pulse_;
    std::shared_ptr<Pulse_Info> OriginalPulseInfo;
    Opr_Type OprType;
    std::unique_ptr<Gpu_pulse<R>> PulseClass;


    Pulse_Type PType;
    double Pulse_Square;
    double begin_time_dependent;//[s]
    double fin_time_dependent;//[s]
    std::function<double(double)> func;

    int Nh;

    Pulse_Info_GPU()=default;

    Pulse_Info_GPU(const std::shared_ptr<Heom_engine_params> &Enginepara,const std::shared_ptr<Pulse_Info> &Pulse_Info_arg,int Nh_arg,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):OriginalPulseInfo(Pulse_Info_arg),Nh(Nh_arg){

        LOG_FUNCTION_CALL();

        OprType=Pulse_Info_arg->OprType;
        PType=Pulse_Info_arg->PType;
        Pulse_Square=Pulse_Info_arg->Pulse_Square;
        begin_time_dependent=Pulse_Info_arg->begin_time_dependent;//[s]
        fin_time_dependent=Pulse_Info_arg->fin_time_dependent;//[s]
        func=Pulse_Info_arg->func;


        Pulse_=Oprator_CPU<EigenMatType,R>(Enginepara,Pulse_Info_arg->Pulse_Operator,Enginepara->Mformat,OprType,Pulse_Info_arg->Operator_Constant);

                if(PType==Pulse_Type::IMPULSE_DIRECT)PulseClass=std::make_unique<Gpu_Impulse_Direct<R>>(Pulse_,Nh,cublashandle_ext,cusparsehandle_ext);


    }

    void Pulse_Interaction(thrust::device_vector<thrust::complex<R>> &rhogpu,thrust::device_vector<thrust::complex<R>> &rhogpu2){
        LOG_FUNCTION_CALL();
        PulseClass->pulse_Interaction(rhogpu,rhogpu2);

    }

};

//Tree
template <typename EigenMatType,typename R>
struct Pulse_Node_GPU{
    std::unique_ptr<Pulse_Info_GPU<EigenMatType,R>> Pinfo;
    std::vector<std::unique_ptr<Pulse_Node_GPU>> Children;

    Pulse_Node_GPU()=default;

    Pulse_Node_GPU(std::unique_ptr<Pulse_Info_GPU<EigenMatType,R>> Pinfo_arg)
    : Pinfo(std::move(Pinfo_arg)) {
    LOG_FUNCTION_CALL();
    }

};

template <typename EigenMatType,typename R>
inline bool Is_Same_Pulse_GPU(const std::shared_ptr<Heom_engine_params> &Enginepara,
                            const std::shared_ptr<Pulse_Info> &p1,
                          const std::shared_ptr<Pulse_Info> &p2,
                          double eps)
{
    LOG_FUNCTION_CALL();
    if (p1->OprType != p2->OprType) return false;

    Oprator_CPU<EigenMatType,R> Pulse1=Oprator_CPU<EigenMatType,R>(Enginepara,p1->Pulse_Operator,Enginepara->Mformat,p1->OprType,p1->Operator_Constant);
    Oprator_CPU<EigenMatType,R> Pulse2=Oprator_CPU<EigenMatType,R>(Enginepara,p2->Pulse_Operator,Enginepara->Mformat,p2->OprType,p2->Operator_Constant);

    std::complex<R> p1coff(
    static_cast<R>(p1->Operator_Constant.real()),
    static_cast<R>(p1->Operator_Constant.imag()));

    std::complex<R> p2coff(
    static_cast<R>(p2->Operator_Constant.real()),
    static_cast<R>(p2->Operator_Constant.imag()));

    EigenMatType p1c=Pulse1.H*p1coff;
    EigenMatType p2c=Pulse2.H*p2coff;

    std::cout << p1c<<std::endl;
    std::cout << std::endl;
    std::cout << p2c<<std::endl;

    

    if (!p1c.isApprox(p2c,eps)) return false;

    
    return true;
}


template <typename EigenMatType, typename R>
std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> Build_Pulse_Tree_GPU(const std::shared_ptr<Heom_engine_params> &Enginepara,
    const std::vector<std::vector<std::shared_ptr<Pulse_Info>>> &PulseInfos,
    size_t expected_depth,
    double eps,int Nh,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext){
    LOG_FUNCTION_CALL();


    std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> root(new Pulse_Node_GPU<EigenMatType,R>());


    for (size_t path_index = 0; path_index < PulseInfos.size(); ++path_index){
        const std::vector<std::shared_ptr<Pulse_Info>> &path = PulseInfos[path_index];

        if (path.size() != expected_depth){
            std::cerr << "[Warning] Pulse path skipped: depth="
                      << path.size() << " expected=" << expected_depth << "\n";
            continue;
        }

        Pulse_Node_GPU<EigenMatType,R>* current = root.get();

        for (size_t depth = 0; depth < path.size(); ++depth){
            const std::shared_ptr<Pulse_Info> &pulse_info = path[depth];
            Pulse_Node_GPU<EigenMatType,R>* next = NULL;


            for (size_t c = 0; c < current->Children.size(); ++c){
                std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> &child =
                    current->Children[c];

                if (child->Pinfo.get()!=NULL){
                    if (Is_Same_Pulse_GPU<EigenMatType,R>(Enginepara,child->Pinfo->OriginalPulseInfo,pulse_info,eps)){
                        next = child.get();
                        break;
                    }
                }
            }

            if (next==NULL){
                int ADOs;
                
                if(depth==(expected_depth-1))ADOs=1;//Probe ADO=0 Only 
                else ADOs=Nh;//Pump Interaction entire ADOs

                std::unique_ptr<Pulse_Info_GPU<EigenMatType,R>> gpu_info(
                    new Pulse_Info_GPU<EigenMatType,R>(
                        Enginepara,
                        pulse_info,
                        ADOs,
                        cublashandle_ext,
                        cusparsehandle_ext
                    )
                );

                std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> new_node(new Pulse_Node_GPU<EigenMatType,R>(std::move(gpu_info)));

                current->Children.push_back(std::move(new_node));
                next = current->Children.back().get();
            }

            current = next;
        }
    }

    return root;
}



///////////////////////OneD////////////////////////

template <typename EigenMatType,typename R>
class OneD_gpu : public Calc_Typegpu<EigenMatType,R>{
    std::shared_ptr<One_D_params> OneDpara_;
    std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> PulseRoot_;


    public:
    OneD_gpu(const Oprator_CPU<EigenMatType,R> &Hamiltonfull,const std::shared_ptr<Heom_engine_params> &Enginepara,std::shared_ptr<One_D_params> & OneDpara,const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext);
    bool Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev) override;

};

template <typename EigenMatType, typename R>
OneD_gpu<EigenMatType,R>::OneD_gpu(
    const Oprator_CPU<EigenMatType,R> &Hamiltonfull,
    const std::shared_ptr<Heom_engine_params> &Enginepara,
    std::shared_ptr<One_D_params> & OneDpara,
    const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):
    OneDpara_(OneDpara),Calc_Typegpu<EigenMatType,R>(Enginepara,bath){
    LOG_FUNCTION_CALL();

        double eps;
        if(this->Enginepara_->Pformat==Precision_Format::FLOAT)eps=1.0e-6;
        if(this->Enginepara_->Pformat==Precision_Format::DOUBLE)eps=1.0e-12;

        PulseRoot_=Build_Pulse_Tree_GPU<EigenMatType,R>(this->Enginepara_,OneDpara_->Pulse_Infos,2,eps,this->Nh,cublashandle_ext,cusparsehandle_ext);

        Dump_Pulse_Tree_To_File_GPU<EigenMatType,R>(
        PulseRoot_.get(),
        this->Enginepara_->outputdir,
        "PulseTree_OneD.txt"
        );



        //Info
    std::string file_path = this->Enginepara_->outputdir+"/OneD_gpu_Info.txt";
    std::ofstream file(file_path ,std::ios::trunc);  
        file << "dt [s]   " <<this->Enginepara_->dt<< "\n";
        file << "Delta Omega [cm-1]  " <<OneDpara_->GRIDInfoT1.domg<< "\n";
        file << "Total Datasize   " <<OneDpara_->GRIDInfoT1.TGRID<< "\n";
        file << "Total Datasize(After Padded)  " <<OneDpara_->GRIDInfoT1.Rd<< "\n";
        file << "Duration Steps of between data and data   " << OneDpara_->GRIDInfoT1.Stepdur<< "\n";
    file.close();


}


template <typename EigenMatType, typename R>
bool OneD_gpu<EigenMatType,R>::Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev){
    LOG_FUNCTION_CALL();

    const size_t TGRID   = OneDpara_->GRIDInfoT1.TGRID;
    const size_t Stepdur = OneDpara_->GRIDInfoT1.Stepdur;
    const size_t Rd      = OneDpara_->GRIDInfoT1.Rd;
    const size_t console_duration      = OneDpara_->console_duration;

    std::vector<std::complex<double>> R1;
    R1.resize(TGRID, std::complex<double>(0.0, 0.0));

    EigenMatType rho_work=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);
    EigenMatType rho_temp=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);

    thrust::device_vector<thrust::complex<R>> rho_temp_gpu;
    thrust::device_vector<thrust::complex<R>> rho_work_gpu;

    rho_temp_gpu.resize(this->Enginepara_->vecsize_pow2);
    rho_work_gpu.resize(this->Enginepara_->vecsize_pow2);

    Pulse_Node_GPU<EigenMatType,R>* root = PulseRoot_.get();

    // --- 深さ 1: Excite ノード ---
    for (size_t e = 0; e < root->Children.size(); ++e)
    {
        Pulse_Node_GPU<EigenMatType,R>* exciteNode =
            root->Children[e].get();
        if (exciteNode->Pinfo.get() == NULL) continue;

        // rho = 平衡状態のコピー
        this->rho=load_from_Equilibration_hdf5<EigenMatType,R>(this->Enginepara_->outputdir);
        EigentoThrustWrapper(this->rho,this->rho2_gpu);//col-maj to col maj



        // --- Excite pulse ---
        exciteNode->Pinfo->Pulse_Interaction(this->rho2_gpu,this->rho_gpu);

        // --- 時間発展ループ（TGRID点） ---
        for (size_t ti = 0; ti < TGRID; ++ti)
        {

            

            // --- Probe 層（深さ2）の全パルスを適用 ---
            for (size_t p = 0; p < exciteNode->Children.size(); ++p){
                Pulse_Node_GPU<EigenMatType,R>* probeNode =
                    exciteNode->Children[p].get();

                if (probeNode->Pinfo.get() == NULL) continue;


                this->thrust_vec_cut_ADO0(this->rho_gpu,rho_work_gpu);          
                probeNode->Pinfo->Pulse_Interaction(rho_work_gpu,rho_temp_gpu);
                ThrusttoEigenWrapper(rho_temp_gpu,rho_temp);

                // --- トレースを加算 ---
                if(!Probe_Tr<EigenMatType,R>((int)ti, R1, this->Enginepara_, rho_temp))return false;

                if(ti%console_duration==0){
                std::cout << "Excite Node  "<<e+1<<"/"<<root->Children.size() <<std::endl;
                std::cout << ti+1<<"/"<<TGRID <<std::endl;
                }
            }

            for (size_t s = 0; s < Stepdur; ++s){
                TimeDev->developT(this->rho_gpu,this->rho2_gpu);
            }


        }
    }

    // --- パッド（Rdまで） ---
    while(R1.size() < Rd){
        R1.push_back(R1[R1.size()-1]);
    }

    // --- HDF5 保存 ---
    save_R_1D_with_time_to_hdf5(
        R1,
        this->Enginepara_->dt,
        Stepdur,
        this->Enginepara_->outputdir
    );

    return true;
}


/////////////////////TwoD//////////////////////////////
template <typename EigenMatType,typename R>
class TwoD_gpu : public Calc_Typegpu<EigenMatType,R>{
    std::shared_ptr<Two_D_params> TwoDpara_;
    std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> PulseRoot_;


    public:
    TwoD_gpu(const Oprator_CPU<EigenMatType,R> &Hamiltonfull,const std::shared_ptr<Heom_engine_params> &Enginepara,std::shared_ptr<Two_D_params> & TwoDpara,const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext);
    bool Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev) override;
    

};

template <typename EigenMatType, typename R>
TwoD_gpu<EigenMatType,R>::TwoD_gpu(
    const Oprator_CPU<EigenMatType,R> &Hamiltonfull,
    const std::shared_ptr<Heom_engine_params> &Enginepara,
    std::shared_ptr<Two_D_params> & TwoDpara,
    const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):
    TwoDpara_(TwoDpara),Calc_Typegpu<EigenMatType,R>(Enginepara,bath){
    LOG_FUNCTION_CALL();

        double eps;
        if(this->Enginepara_->Pformat==Precision_Format::FLOAT)eps=1.0e-6;
        if(this->Enginepara_->Pformat==Precision_Format::DOUBLE)eps=1.0e-12;

        PulseRoot_=Build_Pulse_Tree_GPU<EigenMatType,R>(this->Enginepara_,TwoDpara_->Pulse_Infos,3,eps,this->Nh,cublashandle_ext,cusparsehandle_ext);

        Dump_Pulse_Tree_To_File_GPU<EigenMatType,R>(
        PulseRoot_.get(),
        this->Enginepara_->outputdir,
        "PulseTree_TwoD.txt"
        );



        //Info
    std::string file_path = this->Enginepara_->outputdir+"/TwoD_gpu_Info.txt";
    std::ofstream file(file_path ,std::ios::trunc);  
        file << "dt [s]   " <<this->Enginepara_->dt<< "\n";
        file << "Delta Omega1 [cm-1]  " <<TwoDpara_->GRIDInfoT1.domg<< "\n";
        file << "Max t1 [s]  " <<double(TwoDpara_->GRIDInfoT1.TGRID)*double(TwoDpara_->GRIDInfoT1.Stepdur)*this->Enginepara_->dt<< "\n";
        file << "Total Datasize1   " <<TwoDpara_->GRIDInfoT1.TGRID<< "\n";
        file << "Total Datasize1(After Padded)  " <<TwoDpara_->GRIDInfoT1.Rd<< "\n";
        file << "Duration1 Steps of between data and data   " <<TwoDpara_->GRIDInfoT1.Stepdur<< "\n";



        file << "Delta Omega2 [cm-1]  " <<TwoDpara_->GRIDInfoT2.domg<< "\n";
        file << "Max t2 [s]  " <<double(TwoDpara_->GRIDInfoT2.TGRID)*double(TwoDpara_->GRIDInfoT2.Stepdur)*this->Enginepara_->dt<< "\n";
        file << "Total Datasize2   " <<TwoDpara_->GRIDInfoT2.TGRID<< "\n";
        file << "Total Datasize2(After Padded)  " <<TwoDpara_->GRIDInfoT2.Rd<< "\n";
        file << "Duration2 Steps of between data and data   " << TwoDpara_->GRIDInfoT2.Stepdur<< "\n";



    file.close();


}


template <typename EigenMatType, typename R>
bool TwoD_gpu<EigenMatType,R>::Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev){
    LOG_FUNCTION_CALL();

    const size_t TGRID1   = TwoDpara_->GRIDInfoT1.TGRID;
    const size_t Stepdur1 = TwoDpara_->GRIDInfoT1.Stepdur;
    const size_t Rd1      = TwoDpara_->GRIDInfoT1.Rd;
    const size_t TGRID2   = TwoDpara_->GRIDInfoT2.TGRID;
    const size_t Stepdur2 = TwoDpara_->GRIDInfoT2.Stepdur;
    const size_t Rd2     = TwoDpara_->GRIDInfoT2.Rd;

    const size_t console_duration      = TwoDpara_->console_duration;

    std::vector<std::complex<double>> R1;
    R1.resize(TGRID2, std::complex<double>(0.0, 0.0));

    std::vector<std::vector<std::complex<double>>> R2;
    while(R2.size() < TGRID1){
        R2.push_back(R1);
    }


    EigenMatType rho_work=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);
    EigenMatType rho_temp=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);

    thrust::device_vector<thrust::complex<R>> rho_temp_gpu;
    thrust::device_vector<thrust::complex<R>> rho_work_gpu;

    rho_temp_gpu.resize(this->Enginepara_->vecsize_pow2);
    rho_work_gpu.resize(this->Enginepara_->vecsize_pow2);

    thrust::device_vector<thrust::complex<R>> rho_t1_gpu=this->rho_gpu;//Same size as rho





    Pulse_Node_GPU<EigenMatType,R>* root = PulseRoot_.get();

    // --- 深さ 1: Excite ノード ---
    for (size_t e = 0; e < root->Children.size(); ++e){
        Pulse_Node_GPU<EigenMatType,R>* exciteNode =
            root->Children[e].get();
        if (exciteNode->Pinfo.get() == NULL) continue;

        // rho = 平衡状態のコピー
        this->rho=load_from_Equilibration_hdf5<EigenMatType,R>(this->Enginepara_->outputdir);
        EigentoThrustWrapper(this->rho,this->rho2_gpu);//col-maj to col maj

        // --- Excite pulse ---
        exciteNode->Pinfo->Pulse_Interaction(this->rho2_gpu,this->rho_gpu);

        // --- 時間発展ループ（TGRID1点） ---
        for (size_t ti1 = 0; ti1 < TGRID1; ++ti1){

            rho_t1_gpu=this->rho_gpu;

                // --- pump2 層（深さ2）の全パルスを適用 ---
                for (size_t p1 = 0; p1 < exciteNode->Children.size(); ++p1){
                        Pulse_Node_GPU<EigenMatType,R>* pump1Node =
                        exciteNode->Children[p1].get();

                    if (pump1Node->Pinfo.get() == NULL) continue;

                    pump1Node->Pinfo->Pulse_Interaction(rho_t1_gpu,this->rho_gpu);

                    for (size_t ti2 = 0; ti2 < TGRID2; ++ti2){

                        // --- pump3 層（深さ3）の全パルスを適用 ---
                        for (size_t p2 = 0; p2 < pump1Node->Children.size(); ++p2){
                            Pulse_Node_GPU<EigenMatType,R>* probe2Node =
                            pump1Node->Children[p2].get();

                            if (probe2Node->Pinfo.get() == NULL) continue;


                            this->thrust_vec_cut_ADO0(this->rho_gpu,rho_work_gpu);
                            probe2Node->Pinfo->Pulse_Interaction(rho_work_gpu, rho_temp_gpu);
                            ThrusttoEigenWrapper(rho_temp_gpu,rho_temp);

                            // --- トレースを加算 ---
                            if(!Probe_Tr<EigenMatType,R>((int)ti2, R2[ti1], this->Enginepara_, rho_temp))return false;
                            
                            if(ti2%console_duration==0){
                            std::cout << "Excite Node  "<<e+1<<"/"<<root->Children.size() <<std::endl;
                            std::cout <<"T1  " << ti1+1<<"/"<<TGRID1 <<std::endl;
                            std::cout << "Pump1 Node  "<< p1+1<<"/"<<exciteNode->Children.size() <<std::endl;
                            std::cout <<"T2  " << ti2+1<<"/"<<TGRID2 <<std::endl;
                            std::cout <<std::endl;
                            }
                        }

                        for (size_t s = 0; s < Stepdur2; ++s){
                            TimeDev->developT(this->rho_gpu,this->rho2_gpu);
                        }

                    }


                }

            

            this->rho_gpu=rho_t1_gpu;
            


            for (size_t s = 0; s < Stepdur1; ++s){
                TimeDev->developT(this->rho_gpu,this->rho2_gpu);
            }


        }
    }

    // --- パッド（Rd2まで） ---

    for(int i=0;i<R2.size();i++){
         while(R2[i].size() < Rd2){
            R2[i].push_back(R2[i][R2[i].size()-1]);
        }

    }


    // --- パッド（Rd1まで） ---
    R1.resize(Rd2, std::complex<double>(0.0, 0.0));

    while(R2.size() < Rd1){
        R2.push_back(R1);
    }



    

    // --- HDF5 保存 ---
    save_R_2D_with_time_to_hdf5(
    R2,
    this->Enginepara_->dt,
    Stepdur1,
    Stepdur2,
    this->Enginepara_->outputdir
    );

    return true;
}


///////////////////////ThreeD_Slice////////////////////////
template <typename EigenMatType,typename R>
class ThreeD_Slice_gpu : public Calc_Typegpu<EigenMatType,R>{
    std::shared_ptr<Three_D_Slice_params> ThreeDSlicepara_;
    std::unique_ptr<Pulse_Node_GPU<EigenMatType,R>> PulseRoot_;


    public:
    ThreeD_Slice_gpu(const Oprator_CPU<EigenMatType,R> &Hamiltonfull,const std::shared_ptr<Heom_engine_params> &Enginepara,std::shared_ptr<Three_D_Slice_params> & ThreeDSlicepara,const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext);
    bool Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev) override;
    void Cut_Non_Population_State(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,thrust::device_vector<thrust::complex<R>> &rho_inout);


};

template <typename EigenMatType, typename R>
ThreeD_Slice_gpu<EigenMatType,R>::ThreeD_Slice_gpu(
    const Oprator_CPU<EigenMatType,R> &Hamiltonfull,
    const std::shared_ptr<Heom_engine_params> &Enginepara,
    std::shared_ptr<Three_D_Slice_params> & ThreeDSlicepara,
    const Hierarchy_Bath<EigenMatType,R> &bath,cublasHandle_t cublashandle_ext,cusparseHandle_t cusparsehandle_ext):
    ThreeDSlicepara_(ThreeDSlicepara),Calc_Typegpu<EigenMatType,R>(Enginepara,bath){
    LOG_FUNCTION_CALL();

        double eps;
        if(this->Enginepara_->Pformat==Precision_Format::FLOAT)eps=1.0e-6;
        if(this->Enginepara_->Pformat==Precision_Format::DOUBLE)eps=1.0e-12;

        PulseRoot_=Build_Pulse_Tree_GPU<EigenMatType,R>(this->Enginepara_,ThreeDSlicepara_->Pulse_Infos,4,eps,this->Nh,cublashandle_ext,cusparsehandle_ext);

        Dump_Pulse_Tree_To_File_GPU<EigenMatType,R>(
        PulseRoot_.get(),
        this->Enginepara_->outputdir,
        "PulseTree_3D_Slice.txt"
            );



        //Info
    std::string file_path = this->Enginepara_->outputdir+"/ThreeDSlice_gpu_Info.txt";
    std::ofstream file(file_path ,std::ios::trunc);  
        file << "dt [s]   " <<this->Enginepara_->dt<< "\n";
        file << "Delta Omega1 [cm-1]  " <<ThreeDSlicepara_->GRIDInfoT1.domg<< "\n";
        file << "Max t1 [s]  " <<double(ThreeDSlicepara_->GRIDInfoT1.TGRID)*double(ThreeDSlicepara_->GRIDInfoT1.Stepdur)*this->Enginepara_->dt<< "\n";
        file << "Total Datasize1   " <<ThreeDSlicepara_->GRIDInfoT1.TGRID<< "\n";
        file << "Total Datasize1(After Padded)  " <<ThreeDSlicepara_->GRIDInfoT1.Rd<< "\n";
        file << "Duration1 Steps of between data and data   " << ThreeDSlicepara_->GRIDInfoT1.Stepdur<< "\n";

        file << "Wait Time t2 [s]   " <<this->Enginepara_->dt*double(ThreeDSlicepara_->Wait_step)<< "\n";


        file << "Delta Omega2 [cm-1]  " <<ThreeDSlicepara_->GRIDInfoT2.domg<< "\n";
        file << "Max t2 [s]  " <<double(ThreeDSlicepara_->GRIDInfoT2.TGRID)*double(ThreeDSlicepara_->GRIDInfoT2.Stepdur)*this->Enginepara_->dt<< "\n";
        file << "Total Datasize2   " <<ThreeDSlicepara_->GRIDInfoT2.TGRID<< "\n";
        file << "Total Datasize2(After Padded)  " <<ThreeDSlicepara_->GRIDInfoT2.Rd<< "\n";
        file << "Duration2 Steps of between data and data   " << ThreeDSlicepara_->GRIDInfoT2.Stepdur<< "\n";



    file.close();


}


template <typename EigenMatType, typename R>
bool ThreeD_Slice_gpu<EigenMatType,R>::Impl(std::unique_ptr<time_dev_gpu<R>> &TimeDev){
    LOG_FUNCTION_CALL();

    const size_t TGRID1   = ThreeDSlicepara_->GRIDInfoT1.TGRID;
    const size_t Stepdur1 = ThreeDSlicepara_->GRIDInfoT1.Stepdur;
    const size_t Rd1      = ThreeDSlicepara_->GRIDInfoT1.Rd;
    const size_t Waittme =  ThreeDSlicepara_->Wait_step;
    const size_t TGRID2   = ThreeDSlicepara_->GRIDInfoT2.TGRID;
    const size_t Stepdur2 = ThreeDSlicepara_->GRIDInfoT2.Stepdur;
    const size_t Rd2     = ThreeDSlicepara_->GRIDInfoT2.Rd;

    const size_t console_duration      = ThreeDSlicepara_->console_duration;

    std::vector<std::complex<double>> R1;
    R1.resize(TGRID2, std::complex<double>(0.0, 0.0));

    std::vector<std::vector<std::complex<double>>> R2;
    while(R2.size() < TGRID1){
        R2.push_back(R1);
    }


    EigenMatType rho_work=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);
    EigenMatType rho_temp=EigenMatType::Zero(this->Enginepara_->vecsize_pow2,1);

    thrust::device_vector<thrust::complex<R>> rho_temp_gpu;
    thrust::device_vector<thrust::complex<R>> rho_work_gpu;

    rho_temp_gpu.resize(this->Enginepara_->vecsize_pow2);
    rho_work_gpu.resize(this->Enginepara_->vecsize_pow2);

     thrust::device_vector<thrust::complex<R>> rho_t1_gpu=this->rho_gpu;//Same size as rho
     thrust::device_vector<thrust::complex<R>> rho_tw_gpu=this->rho_gpu;//Same size as rho

    Pulse_Node_GPU<EigenMatType,R>* root = PulseRoot_.get();

    // --- 深さ 1: Excite ノード ---
    for (size_t e = 0; e < root->Children.size(); ++e){
        Pulse_Node_GPU<EigenMatType,R>* exciteNode =
            root->Children[e].get();
        if (exciteNode->Pinfo.get() == NULL) continue;

        // rho = 平衡状態のコピー
        this->rho=load_from_Equilibration_hdf5<EigenMatType,R>(this->Enginepara_->outputdir);
        EigentoThrustWrapper(this->rho,this->rho2_gpu);//col-maj to col maj
        // --- Excite pulse ---
        exciteNode->Pinfo->Pulse_Interaction(this->rho2_gpu,this->rho_gpu);

        // --- 時間発展ループ（TGRID1点） ---
        for (size_t ti1 = 0; ti1 < TGRID1; ++ti1){

            rho_t1_gpu=this->rho_gpu;

            // --- pump1 層（深さ2）の全パルスを適用 ---
            for (size_t p1 = 0; p1 < exciteNode->Children.size(); ++p1){
                Pulse_Node_GPU<EigenMatType,R>* pump1Node =
                exciteNode->Children[p1].get();

                if (pump1Node->Pinfo.get() == NULL) continue;

                // --- pump1 pulse ---
                pump1Node->Pinfo->Pulse_Interaction(rho_t1_gpu,this->rho_gpu);

                Cut_Non_Population_State(this->Enginepara_,this->rho_gpu);

                for (size_t s = 0; s <Waittme; ++s){
                    TimeDev->developT(this->rho_gpu,this->rho2_gpu);
                }

                rho_tw_gpu=this->rho_gpu;

                // --- pump2 層（深さ3）の全パルスを適用 ---
                for (size_t p2 = 0; p2 < pump1Node->Children.size(); ++p2){
                        Pulse_Node_GPU<EigenMatType,R>* pump2Node =
                        pump1Node->Children[p2].get();

                    if (pump2Node->Pinfo.get() == NULL) continue;

                    pump2Node->Pinfo->Pulse_Interaction(rho_tw_gpu,this->rho_gpu);

                    for (size_t ti2 = 0; ti2 < TGRID2; ++ti2){

                        // --- pump3 層（深さ4）の全パルスを適用 ---
                        for (size_t p3 = 0; p3 < pump2Node->Children.size(); ++p3){
                            Pulse_Node_GPU<EigenMatType,R>* probe3Node =
                            pump2Node->Children[p3].get();

                            if (probe3Node->Pinfo.get() == NULL) continue;




                            this->thrust_vec_cut_ADO0(this->rho_gpu,rho_work_gpu);
                            probe3Node->Pinfo->Pulse_Interaction(rho_work_gpu, rho_temp_gpu);
                            ThrusttoEigenWrapper(rho_temp_gpu,rho_temp);

                            // --- トレースを加算 ---
                            if(!Probe_Tr<EigenMatType,R>((int)ti2, R2[ti1], this->Enginepara_, rho_temp))return false;
                            
                            if(ti2%console_duration==0){
                            std::cout << "Excite Node  "<<e+1<<"/"<<root->Children.size() <<std::endl;
                            std::cout <<"T1  " << ti1+1<<"/"<<TGRID1 <<std::endl;
                            std::cout << "Pump1 Node  "<< p1+1<<"/"<<exciteNode->Children.size() <<std::endl;
                            std::cout << "Pump2 Node  "<< p2+1<<"/"<<pump1Node->Children.size() <<std::endl;
                            std::cout <<"T2  " << ti2+1<<"/"<<TGRID2 <<std::endl;
                            std::cout <<std::endl;
                            }
                        }

                        for (size_t s = 0; s < Stepdur2; ++s){
                            TimeDev->developT(this->rho_gpu,this->rho2_gpu);
                        }

                    }


                }

            }

            this->rho_gpu=rho_t1_gpu;
            


            for (size_t s = 0; s < Stepdur1; ++s){
                TimeDev->developT(this->rho_gpu,this->rho2_gpu);
            }


        }
    }

    // --- パッド（Rd2まで） ---

    for(int i=0;i<R2.size();i++){
         while(R2[i].size() < Rd2){
            R2[i].push_back(R2[i][R2[i].size()-1]);
        }

    }

    // --- パッド（Rd1まで） ---
    R1.resize(Rd2, std::complex<double>(0.0, 0.0));

    while(R2.size() < Rd1){
        R2.push_back(R1);
    }



    

    // --- HDF5 保存 ---
   save_R_3D_slice_with_time_to_hdf5(
    R2,
    this->Enginepara_->dt,
    Stepdur1,
    Stepdur2,
    this->Enginepara_->outputdir,
    double(ThreeDSlicepara_->Wait_step) * this->Enginepara_->dt
    );

    return true;
}



template<typename R>
inline  __global__ void cut_non_population_kernel(thrust::complex<R>* rho,int vecsize,int Nh){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = vecsize * vecsize * Nh;

    if (idx >= total) return;

    const int local = idx % (vecsize * vecsize);
    const int row   = local % vecsize;
    const int col   = local / vecsize;

    if (row != col) {
        rho[idx] = thrust::complex<R>(0, 0);
    }
}


template <typename EigenMatType, typename R>
void ThreeD_Slice_gpu<EigenMatType,R>::Cut_Non_Population_State(const std::shared_ptr<Heom_engine_params> &Enginepara_arg,thrust::device_vector<thrust::complex<R>> &rho_inout){
    const int vecsize = Enginepara_arg->vecsize;
    const int Nh      = this->Nh;

    const int total = vecsize * vecsize * Nh;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;

    cut_non_population_kernel<R><<<blocks, threads>>>(
            thrust::raw_pointer_cast(rho_inout.data()),
            vecsize,
            Nh
        );

    //cudaDeviceSynchronize();
}
