import numpy as np
from .. import heom_module


def create_1D_profile(
    EngineParams: heom_module.Heom_engine_params,
    Pulse_Infos: list[list[heom_module.Pulse_Info]],
    domg_max: float,
    Nyquist_minimum: float,
    Observe_limit: float,
    console_duration : int = 10,
) -> heom_module.One_D_params:

    OneDprof = heom_module.One_D_params(EngineParams,console_duration,domg_max,Nyquist_minimum,Observe_limit)

    OneDprof.Pulse_Infos = Pulse_Infos

    return OneDprof




def create_2D_profile(
    EngineParams: heom_module.Heom_engine_params,
    Pulse_Infos: list[list[heom_module.Pulse_Info]],
    domg_max1: float,
    Nyquist_minimum1: float,
    Observe_limit1: float,
    domg_max2: float,
    Nyquist_minimum2: float,
    Observe_limit2: float,
    console_duration : int = 10,
) -> heom_module.Two_D_params:

    TwoDprof = heom_module.Two_D_params(EngineParams,console_duration,domg_max1,Nyquist_minimum1,Observe_limit1,domg_max2,Nyquist_minimum2,Observe_limit2)

    TwoDprof.Pulse_Infos = Pulse_Infos

    return TwoDprof



def create_3D_Slice_profile(
    EngineParams: heom_module.Heom_engine_params,
    Pulse_Infos: list[list[heom_module.Pulse_Info]],
    domg_max1: float,
    Nyquist_minimum1: float,
    Observe_limit1: float,
    Wait_time: float,
    domg_max2: float,
    Nyquist_minimum2: float,
    Observe_limit2: float,
    console_duration : int = 10,
    Is_population_state_only : bool = False,
) -> heom_module.Three_D_Slice_params:

    ThreeDSprof = heom_module.Three_D_Slice_params(EngineParams,console_duration,domg_max1,Nyquist_minimum1,Observe_limit1,Wait_time,domg_max2,Nyquist_minimum2,Observe_limit2,Is_population_state_only)

    ThreeDSprof.Pulse_Infos = Pulse_Infos

    return ThreeDSprof
