
import HEOM_2DVS

import numpy as np




def NMR_3Spin_SameBath():
    enginepara= HEOM_2DVS.create_system_parameter(0.2e-12,4,300,HEOM_2DVS.heom_module.Timedev_Type.RK4LS)
    adopara= HEOM_2DVS.create_ado_creating_type(HEOM_2DVS.heom_module.ADO_Construction_Type.Tolerance,1.0e-12)

    H1 = np.array([[1.4, 0],
                [0, -1.4]], dtype=np.complex128)

    H2 = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)

    H3 = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)


    I=np.array([[1.0, 0],
                [0, 1.0]], dtype=np.complex128)

    Sz = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)



    Hmat1 = HEOM_2DVS.Create_Matrix_Group([H1,I,I])
    Hmat2 = HEOM_2DVS.Create_Matrix_Group([I,H2,I])
    Hmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,H3])
    Hmat4 = HEOM_2DVS.Create_Matrix_Group([Sz,Sz,I])
    Hmat5 = HEOM_2DVS.Create_Matrix_Group([Sz,I,Sz])

    H=[Hmat1,Hmat2,Hmat3,0.3*Hmat4,0.3*Hmat5]

    Vhs = np.array([[0.1, 0.1],
                [0.1, -0.1]], dtype=np.complex128)

    Vmat1 = HEOM_2DVS.Create_Matrix_Group([Vhs,I,I])
    Vmat2 = HEOM_2DVS.Create_Matrix_Group([I,Vhs,I])
    Vmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Vhs])

    V1=[Vmat1,Vmat2,Vmat3]


    Bath = [HEOM_2DVS.create_bath_Drude(enginepara,0.005,0.015,V1)]

    engine = HEOM_2DVS.heom_module.HEOM_Energy_engine_cpu(
        project_name="NMR_3Spin_SameBath_cpu",
        Pformat=HEOM_2DVS.heom_module.Precision_Format.DOUBLE,
        Mformat=HEOM_2DVS.heom_module.Matrix_Format.SPARSE,
        Enginepara=enginepara,
        ADOpara=adopara,
        Hamiltonian=H,
        baths=Bath
    )


    eq_params = HEOM_2DVS.heom_module.Equilibration_params(0,10,10)
    engine.Calc_Equilibration_cpu(eq_params)


    Pu = np.array([[np.cos(np.pi*0.5*0.5), -1j*np.sin(np.pi*0.5*0.5)],
                [-1j*np.sin(np.pi*0.5*0.5), np.cos(np.pi*0.5*0.5)]], dtype=np.complex128)
    Pumat1 = HEOM_2DVS.Create_Matrix_Group([Pu,I,I])
    Pumat2 = HEOM_2DVS.Create_Matrix_Group([I,Pu,I])
    Pumat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Pu])


    Pumpmat = [Pumat1,Pumat2,Pumat3]

    Pr = np.array([[0.0, 1.0],
                [0.0, 0.0]], dtype=np.complex128)

    Prmat1 = HEOM_2DVS.Create_Matrix_Group([Pr,I,I])
    Prmat2 = HEOM_2DVS.Create_Matrix_Group([I,Pr,I])
    Prmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Pr])


    Probemat = [Prmat1,Prmat2,Prmat3]


    pump = HEOM_2DVS.heom_module.Pulse_Info(
            Pulse_Operator=Pumpmat,
            OprType=HEOM_2DVS.heom_module.Opr_Type.Unitary,
            PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
            Operator_Constant=1.0
        )

    probe = HEOM_2DVS.heom_module.Pulse_Info(
            Pulse_Operator=Probemat,
            OprType=HEOM_2DVS.heom_module.Opr_Type.Left,
            PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
            Operator_Constant=1.0
        )


    Pulse_Infos1D = [
        [pump, probe]
        ]
    


    OneDprof = HEOM_2DVS.create_1D_profile(enginepara,Pulse_Infos1D,0.01,64,1.0e-9,console_duration=100)


    engine.Calc_1D_cpu(OneDprof)


    path=engine.get_output_dir()

    HEOM_2DVS.export_time_domain_1D(path,mode="real")
    HEOM_2DVS.export_time_domain_1D(path,mode="imag")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "imag")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "real")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "abs")



def NMR_3Spin_DifferentBath():
    enginepara= HEOM_2DVS.create_system_parameter(0.2e-12,4,300,HEOM_2DVS.heom_module.Timedev_Type.RK4LS)
    adopara= HEOM_2DVS.create_ado_creating_type(HEOM_2DVS.heom_module.ADO_Construction_Type.Tolerance,1.0e-12)

    H1 = np.array([[1.4, 0],
                [0, -1.4]], dtype=np.complex128)

    H2 = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)

    H3 = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)


    I=np.array([[1.0, 0],
                [0, 1.0]], dtype=np.complex128)

    Sz = np.array([[0.5, 0],
                [0, -0.5]], dtype=np.complex128)



    Hmat1 = HEOM_2DVS.Create_Matrix_Group([H1,I,I])
    Hmat2 = HEOM_2DVS.Create_Matrix_Group([I,H2,I])
    Hmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,H3])
    Hmat4 = HEOM_2DVS.Create_Matrix_Group([Sz,Sz,I])
    Hmat5 = HEOM_2DVS.Create_Matrix_Group([Sz,I,Sz])

    H=[Hmat1,Hmat2,Hmat3,0.3*Hmat4,0.3*Hmat5]

    Vhs = np.array([[0.1, 0.1],
                [0.1, -0.1]], dtype=np.complex128)

    Vmat1 = HEOM_2DVS.Create_Matrix_Group([Vhs,I,I])
    Vmat2 = HEOM_2DVS.Create_Matrix_Group([I,Vhs,I])
    Vmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Vhs])

    V1=[Vmat1]
    V2=[Vmat2]
    V3=[Vmat3]


    Bath = [HEOM_2DVS.create_bath_Drude(enginepara,0.005,0.015,V1),HEOM_2DVS.create_bath_Drude(enginepara,0.005,0.015,V2),HEOM_2DVS.create_bath_Drude(enginepara,0.005,0.015,V3)]

    engine = HEOM_2DVS.heom_module.HEOM_Energy_engine_cpu(
        project_name="NMR_3Spin_DifferentBath_cpu",
        Pformat=HEOM_2DVS.heom_module.Precision_Format.DOUBLE,
        Mformat=HEOM_2DVS.heom_module.Matrix_Format.SPARSE,
        Enginepara=enginepara,
        ADOpara=adopara,
        Hamiltonian=H,
        baths=Bath
    )


    eq_params = HEOM_2DVS.heom_module.Equilibration_params(0,10,10)
    engine.Calc_Equilibration_cpu(eq_params)


    Pu = np.array([[np.cos(np.pi*0.5*0.5), -1j*np.sin(np.pi*0.5*0.5)],
                [-1j*np.sin(np.pi*0.5*0.5), np.cos(np.pi*0.5*0.5)]], dtype=np.complex128)
    Pumat1 = HEOM_2DVS.Create_Matrix_Group([Pu,I,I])
    Pumat2 = HEOM_2DVS.Create_Matrix_Group([I,Pu,I])
    Pumat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Pu])


    Pumpmat = [Pumat1,Pumat2,Pumat3]

    Pr = np.array([[0.0, 1.0],
                [0.0, 0.0]], dtype=np.complex128)

    Prmat1 = HEOM_2DVS.Create_Matrix_Group([Pr,I,I])
    Prmat2 = HEOM_2DVS.Create_Matrix_Group([I,Pr,I])
    Prmat3 = HEOM_2DVS.Create_Matrix_Group([I,I,Pr])


    Probemat = [Prmat1,Prmat2,Prmat3]


    pump = HEOM_2DVS.heom_module.Pulse_Info(
            Pulse_Operator=Pumpmat,
            OprType=HEOM_2DVS.heom_module.Opr_Type.Unitary,
            PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
            Operator_Constant=1.0
        )

    probe = HEOM_2DVS.heom_module.Pulse_Info(
            Pulse_Operator=Probemat,
            OprType=HEOM_2DVS.heom_module.Opr_Type.Left,
            PType=HEOM_2DVS.heom_module.Pulse_Type.IMPULSE_DIRECT,
            Operator_Constant=1.0
        )


    Pulse_Infos1D = [
        [pump, probe]
        ]
    


    OneDprof = HEOM_2DVS.create_1D_profile(enginepara,Pulse_Infos1D,0.01,64,1.0e-9,console_duration=100)


    engine.Calc_1D_cpu(OneDprof)


    path=engine.get_output_dir()

    HEOM_2DVS.export_time_domain_1D(path,mode="real")
    HEOM_2DVS.export_time_domain_1D(path,mode="imag")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "imag")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "real")
    HEOM_2DVS.export_freq_domain_1D(path,fft="fft",mode = "abs")


NMR_3Spin_SameBath()
NMR_3Spin_DifferentBath()
