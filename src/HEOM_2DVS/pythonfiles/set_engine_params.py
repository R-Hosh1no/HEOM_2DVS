from .. import heom_module

def create_system_parameter(dt, omega_const, T, Tdevtype) -> heom_module.Heom_engine_params:
    return heom_module.Heom_engine_params(
        dt,
        omega_const,
        T,
        Tdevtype,
    )
