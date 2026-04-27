#include "heom_energy_rep_engine.hpp"         
#include <filesystem>

namespace Initial_Folder_Operation_CPU{

std::string prepare_output_directory(const std::string& project_name) {
    LOG_FUNCTION_CALL();
    namespace fs = std::filesystem;

    fs::path output_dir = fs::current_path() / "output";
    fs::path project_dir = output_dir / project_name;

    if (!fs::exists(output_dir)) {
        fs::create_directory(output_dir);
    }

    if (!fs::exists(project_dir)) {
        fs::create_directory(project_dir);
    }

    return project_dir.string();
}

}  



HEOM_Energy_engine_cpu::HEOM_Energy_engine_cpu(
        const std::string& project_name,
        Precision_Format Pformat_arg,
        Matrix_Format Mformat_arg,
        std::shared_ptr<Heom_engine_params> &Enginepara_arg,
        std::shared_ptr<Heom_bath_params> &bathpara_arg,
        const std::vector<std::shared_ptr<OperatorWrapper>>& Hamiltonian,
        const std::vector<std::shared_ptr<BathWrapper>>& baths
        ):Enginepara(Enginepara_arg),Hamiltonian_(Hamiltonian){
            LOG_FUNCTION_CALL();
            #pragma omp parallel
            {
            #pragma omp single
            std::cout << "Running with " << omp_get_num_threads() << " threads.\n";
            }


            std::vector<int> Hsize_;
            std::string outputdir;


        if(Hamiltonian.size()==0)throw std::runtime_error(
            "HEOM Engine Error: No Hamiltonian provided.\n"
            "At least one Hamiltonian matrix is required (Hamiltonian.size() == 0)."
        );

        for(int j=0;j<Hamiltonian[0]->MatHs.size();j++){
            if(Hamiltonian[0]->MatHs[j].cols!=Hamiltonian[0]->MatHs[j].rows)throw std::runtime_error(
            "HEOM Engine Error: Hamiltonian matrix is not square.\n"
            "Hamiltonian[0].MatHs[" + std::to_string(j) + "] has size "
            + std::to_string(Hamiltonian[0]->MatHs[j].rows) + " x "
            + std::to_string(Hamiltonian[0]->MatHs[j].cols) + ".\n"
            "All Hamiltonian matrices must be square (NxN)."
            );
            Hsize_.push_back(Hamiltonian[0]->MatHs[j].cols);
        }
        
        for(int i=1;i<Hamiltonian.size();i++){
            for(int j=0;j<Hamiltonian[i]->MatHs.size();j++){
            if(Hamiltonian[i]->MatHs[j].cols!=Hamiltonian[i]->MatHs[j].rows)throw std::runtime_error(
            "HEOM Engine Error: Hamiltonian size mismatch.\n"
            "Hamiltonian[" + std::to_string(i) + "].MatHs[" + std::to_string(j) + "] "
            "has size " + std::to_string(Hamiltonian[i]->MatHs[j].rows) + " x "
            + std::to_string(Hamiltonian[i]->MatHs[j].cols) + ", expected "
            + std::to_string(Hsize_[j]) + " x " + std::to_string(Hsize_[j]) + ".\n"
            "All Hamiltonians for each excitation level must have identical dimensions."
            );
            }
        } 



        ///////////////////////////////////////////////////

        outputdir=Initial_Folder_Operation_CPU::prepare_output_directory(project_name);

        Enginepara->internal_set(outputdir,Hsize_,Pformat_arg,Mformat_arg);
        
        if(Enginepara->Pformat==Precision_Format::FLOAT){
            Hamiltonfull_f=Oprator_CPU<Eigen::MatrixXcf,float>(Enginepara,Hamiltonian_,Mformat_arg,Opr_Type::Hyper,-std::complex<float>(0.0,1.0));
            Bathf=Hierarchy_Bath<Eigen::MatrixXcf,float>(Enginepara,bathpara_arg,baths,Mformat_arg);
            Tdevclassf=std::make_unique<time_dev_cpu<Eigen::MatrixXcf,float>>(Hamiltonfull_f,Bathf,Enginepara);
        }
        if(Enginepara->Pformat==Precision_Format::DOUBLE){
            Hamiltonfull_d=Oprator_CPU<Eigen::MatrixXcd,double>(Enginepara,Hamiltonian_,Mformat_arg,Opr_Type::Hyper,-std::complex<double>(0.0,1.0));
            Bathd=Hierarchy_Bath<Eigen::MatrixXcd,double>(Enginepara,bathpara_arg,baths,Mformat_arg);
            Tdevclassd=std::make_unique<time_dev_cpu<Eigen::MatrixXcd,double>>(Hamiltonfull_d,Bathd,Enginepara);
        }

        

        }


