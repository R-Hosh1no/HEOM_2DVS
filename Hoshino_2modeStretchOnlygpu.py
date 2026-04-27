
import HEOM_2DVS

import numpy as np





def Mode_2_GPU(directly: str,maxlev: int):
    
    enginepara= HEOM_2DVS.create_system_parameter(2.5e-16,4000,300,HEOM_2DVS.heom_module.Timedev_Type.RK4LS)
    adopara= HEOM_2DVS.create_ado_creating_type(HEOM_2DVS.heom_module.ADO_Construction_Type.Tolerance,5.0e-15)

    #Hamiltonian
    eigobj1= HEOM_2DVS.Make_Hamiltonian_Eigenvector_LHMM(
        dimensions=2,
        meshs=[70,70],
        max_q=[3.5,3.5],
        max_levels=maxlev,
        potential_separate=[
        lambda x: 0.5*(3570.0/4000.0)**2 * x**2-0.5*0.1667*(3570.0/4000.0)**3*x**3,  
        lambda y: 0.5*(3470.0/4000.0)**2 * y**2-0.5*0.1667*(3470.0/4000.0)**3*y**3  
        ],
        potential_cross=lambda x,y: 
                                    -0.005*(3570.0/4000.0)*x*(3470.0/4000.0)*y*1.0
                                    +0.32*0.1667*(3570.0/4000.0)**2*x**2*(3470.0/4000.0)*y*1.0
                                    -0.0042*0.1667*(3570.0/4000.0)*x*(3470.0/4000.0)**2*y**2*1.0
                                     ,
        diag_level=2
    )


    H = eigobj1.get_Hamiltonian()
    
    #print(H)
    print(eigobj1.get_eigenvalues())

    
    H0 = np.array(H, dtype=np.complex128)

    Hmat1 = HEOM_2DVS.Create_Matrix_Group([H0])

    H=[Hmat1]

    #bath

    bathx = eigobj1.Coordinate_to_Matrix(lambda x,y: 0.0*x+x**2)
    bathy = eigobj1.Coordinate_to_Matrix(lambda x,y: 0.0*y+y**2)



    Vhs1 = np.array(bathx, dtype=np.complex128)
    Vhs2 = np.array(bathy, dtype=np.complex128)


    Vmat1 = HEOM_2DVS.Create_Matrix_Group([Vhs1])
    Vmat2 = HEOM_2DVS.Create_Matrix_Group([Vhs2])

    V1=[Vmat1]
    V2=[Vmat2]

    #Bath = [HEOM_2DVS.create_bath_Drude(enginepara,9.0*(3570.0/4000.0)**2,20,V1),HEOM_2DVS.create_bath_Drude(enginepara,9.0*(3470.0/4000.0)**2,20,V2)]
    Bath = [HEOM_2DVS.create_bath_Drude_Pade(enginepara,9.0*(3570.0/4000.0)**2,20,V1,jsize=5),HEOM_2DVS.create_bath_Drude_Pade(enginepara,9.0*(3470.0/4000.0)**2,20,V2,jsize=5)]

    engine = HEOM_2DVS.heom_module.HEOM_Energy_engine_gpu(
    project_name=directly,
    Pformat=HEOM_2DVS.heom_module.Precision_Format.DOUBLE,
    Mformat=HEOM_2DVS.heom_module.Matrix_Format.SPARSE,
    Enginepara=enginepara,
    ADOpara=adopara,
    Hamiltonian=H,
    baths=Bath
    )

    path=engine.get_output_dir()

    
    eq_params = HEOM_2DVS.heom_module.Equilibration_params(0,10,10,True)
    engine.Calc_Equilibration_gpu(eq_params)




    pumpxyz = eigobj1.Coordinate_to_Matrix(lambda x,y: 3.3*(3570.0/4000.0)*x+1.2e-2*(3570.0/4000.0)**2*x**2
                                                        +3.3*(3470.0/4000.0)*y+1.2e-2*(3470.0/4000.0)**2*y**2
                                                        )


    pump = np.array(pumpxyz, dtype=np.complex128)

    Pumat1 = HEOM_2DVS.Create_Matrix_Group([pump])

    Pumpmat = [Pumat1]

    pump_ = HEOM_2DVS.heom_module.Pulse_Info(
        Pulse_Operator=Pumpmat,
        OprType=HEOM_2DVS.heom_module.Opr_Type.Hyper,
        PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
        Operator_Constant=1j
    )




    probexyz = eigobj1.Coordinate_to_Matrix(lambda x,y: 3.3*(3570.0/4000.0)*x+1.2e-2*(3570.0/4000.0)**2*x**2
                                                        +3.3*(3470.0/4000.0)*y+1.2e-2*(3470.0/4000.0)**2*y**2)



    probe = np.array(probexyz, dtype=np.complex128)

    Prmat1 = HEOM_2DVS.Create_Matrix_Group([probe])

    Probemat = [Prmat1]

    probe_ = HEOM_2DVS.heom_module.Pulse_Info(
        Pulse_Operator=Probemat,
        OprType=HEOM_2DVS.heom_module.Opr_Type.Left,
        PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
        Operator_Constant=1.0
    )

    Pulse_Infos_OneD = [
    [pump_, probe_]
    ]


    OneDprof = HEOM_2DVS.create_1D_profile(enginepara,Pulse_Infos_OneD,4.0,8000,1.2e-12,console_duration=10)

    engine.Calc_1D_gpu(OneDprof)


    
    

    HEOM_2DVS.export_freq_domain_1D(path,mode = "imag")



    Pulse_Infos_ThreeD = [ [pump_, pump_, pump_,probe_]]


    ThreeDSprof = HEOM_2DVS.create_3D_Slice_profile(enginepara,Pulse_Infos_ThreeD,4.0,8000,300e-15,0.0e-15,4.0,8000,300e-15,50,Is_population_state_only = True)
    engine.Calc_3D_Slice_gpu(ThreeDSprof)
    ThreeDSprof = HEOM_2DVS.create_3D_Slice_profile(enginepara,Pulse_Infos_ThreeD,4.0,8000,300e-15,50.0e-15,4.0,8000,300e-15,50,Is_population_state_only = True)
    engine.Calc_3D_Slice_gpu(ThreeDSprof)
    ThreeDSprof = HEOM_2DVS.create_3D_Slice_profile(enginepara,Pulse_Infos_ThreeD,4.0,8000,300e-15,100.0e-15,4.0,8000,300e-15,50,Is_population_state_only = True)
    engine.Calc_3D_Slice_gpu(ThreeDSprof)

    
    
    HEOM_2DVS.export_freq_domain_3D_slice(path,Correlation=True,
                                save_eps=True,
                                omega_1_min=0,
                                omega_1_max=4000,
                                omega_3_min=0,
                                omega_3_max=4000,
                                SN_cut=0.000,
                                weak_boost=1.0,
                                Levels=41,
                                mode="imag")
    
    HEOM_2DVS.export_freq_domain_3D_slice(path,Correlation=True,
                                save_eps=True,
                                omega_1_min=0,
                                omega_1_max=4000,
                                omega_3_min=0,
                                omega_3_max=4000,
                                SN_cut=0.000,
                                weak_boost=0.1,
                                Levels=41,
                                mode="imag")
    



Mode_2_GPU("2mode_HoshinoStretchOnly3state_gpu",2)
#Mode_2_GPU("2mode_HoshinoStretchOnly4state_gpu",3)
