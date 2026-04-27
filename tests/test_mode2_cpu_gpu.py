import numpy as np
import pytest


def _build_common_objects(HEOM_2DVS):
    enginepara = HEOM_2DVS.create_system_parameter(
        2.5e-16,
        4000,
        300,
        HEOM_2DVS.heom_module.Timedev_Type.RK4LS
    )

    adopara = HEOM_2DVS.create_ado_creating_type(
        HEOM_2DVS.heom_module.ADO_Construction_Type.Tolerance,
        1.0e-10
    )

    eigobj1 = HEOM_2DVS.Make_Hamiltonian_Eigenvector_LHMM(
        dimensions=2,
        meshs=[50, 50],
        max_q=[3.5, 3.5],
        max_levels=2,
        potential_separate=[
            lambda x: 0.5*(3570.0/4000.0)**2 * x**2
                      -0.5*0.1667*(3570.0/4000.0)**3*x**3,
            lambda y: 0.5*(3470.0/4000.0)**2 * y**2
                      -0.5*0.1667*(3470.0/4000.0)**3*y**3,
        ],
        potential_cross=lambda x, y: 0.0,
        diag_level=2,
    )

    H0 = np.array(eigobj1.get_Hamiltonian(), dtype=np.complex128)
    H = [HEOM_2DVS.Create_Matrix_Group([H0])]

    bathx = eigobj1.Coordinate_to_Matrix(lambda x, y: x**2)
    bathy = eigobj1.Coordinate_to_Matrix(lambda x, y: y**2)

    Vhs1 = np.array(bathx, dtype=np.complex128)
    Vhs2 = np.array(bathy, dtype=np.complex128)


    Vmat1 = HEOM_2DVS.Create_Matrix_Group([Vhs1])
    Vmat2 = HEOM_2DVS.Create_Matrix_Group([Vhs2])

    V1=[Vmat1]
    V2=[Vmat2]

    baths = [
        HEOM_2DVS.create_bath_Drude(
            enginepara, 9.0*(3570.0/4000.0)**2, 20, V1
        ),
        HEOM_2DVS.create_bath_Drude(
            enginepara, 9.0*(3470.0/4000.0)**2, 20, V2
        ),
    ]

    return enginepara, adopara, H, baths, eigobj1


def test_mode2_cpu_runs_to_end():
    import HEOM_2DVS
    print(HEOM_2DVS.__file__)
    enginepara, adopara, H, baths, eigobj1 = _build_common_objects(HEOM_2DVS)

    engine = HEOM_2DVS.heom_module.HEOM_Energy_engine_cpu(
        project_name="testcpu",
        Pformat=HEOM_2DVS.heom_module.Precision_Format.DOUBLE,
        Mformat=HEOM_2DVS.heom_module.Matrix_Format.SPARSE,
        Enginepara=enginepara,
        ADOpara=adopara,
        Hamiltonian=H,
        baths=baths,
    )

    eq_params = HEOM_2DVS.heom_module.Equilibration_params(
        1000, 10, 10, True
    )

    engine.Calc_Equilibration_cpu(eq_params)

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


    OneDprof = HEOM_2DVS.create_1D_profile(enginepara,Pulse_Infos_OneD,4.0,8000,0.1e-12,console_duration=10)

    engine.Calc_1D_cpu(OneDprof)

    


def test_mode2_gpu_runs_to_end_if_available():
    import HEOM_2DVS
    print(HEOM_2DVS.__file__)
    if not hasattr(HEOM_2DVS.heom_module, "HEOM_Energy_engine_gpu"):
        pytest.skip("GPU engine not available in this build")

    enginepara, adopara, H, baths, eigobj1 = _build_common_objects(HEOM_2DVS)

    engine = HEOM_2DVS.heom_module.HEOM_Energy_engine_gpu(
        project_name="testgpu",
        Pformat=HEOM_2DVS.heom_module.Precision_Format.DOUBLE,
        Mformat=HEOM_2DVS.heom_module.Matrix_Format.SPARSE,
        Enginepara=enginepara,
        ADOpara=adopara,
        Hamiltonian=H,
        baths=baths,
    )

    eq_params = HEOM_2DVS.heom_module.Equilibration_params(
        1000, 10, 10, True
    )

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


    OneDprof = HEOM_2DVS.create_1D_profile(enginepara,Pulse_Infos_OneD,4.0,8000,0.1e-12,console_duration=10)

    engine.Calc_1D_gpu(OneDprof)
