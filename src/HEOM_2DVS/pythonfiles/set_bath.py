import numpy as np
from .pade_coeff import pade_coeffs
from .. import heom_module
import math

def create_ado_creating_type(ado_creating_type:heom_module.ADO_Construction_Type,constant: int|float)-> heom_module.Heom_bath_params:

    ado_creation_type = heom_module.Heom_bath_params(ado_creating_type,constant)

    return ado_creation_type


def create_bath_Drude(Engine_params:heom_module.Heom_engine_params ,zeta ,gamma ,MatV: list[heom_module.OperatorWrapper],maxlevelbath=2100000000)-> heom_module.BathWrapper:

    
    hbar = 1.054571817e-34
    kb = 1.380649e-23
    light_speed = 2.99792458e8
    beta=1.0/(kb*Engine_params.T)
    omega_rad_s=np.pi*2.0*100.0*light_speed*Engine_params.omega_const

    bhw=beta*hbar*omega_rad_s


    omg_const=Engine_params.omega_const
    gamma=gamma/omg_const


    bw = heom_module.BathWrapper(
        MatV ,
        maxlevelbath,
        Phi=1.0,
        Theta_r0=-1j*0.5*zeta*gamma*gamma,
        Theta_cn=[zeta*gamma/bhw],
        Gzi_xx=0.0,
        nu=[gamma]
    )

    return bw

def create_bath_Drude_Pade(Engine_params:heom_module.Heom_engine_params ,zeta ,gamma ,MatV: list[heom_module.OperatorWrapper], jsize:int, bathBF:str="B",PadeType:str="N-1/N",maxlevelbath=2100000000)-> heom_module.BathWrapper:

    
    hbar = 1.054571817e-34
    kb = 1.380649e-23
    light_speed = 2.99792458e8
    beta=1.0/(kb*Engine_params.T)
    omega_rad_s=np.pi*2.0*100.0*light_speed*Engine_params.omega_const

    bhw=beta*hbar*omega_rad_s
    omg_const=Engine_params.omega_const
    gamma=gamma/omg_const
    bhg=bhw*gamma

    gzi, eta, Rn = pade_coeffs(jsize,bathBF,PadeType)

    nu=[]
    for i in range(0,jsize):
        nu.append((gzi[i])/(bhw))

    gnu=[]
    gnu.append(gamma)
    for i in range(0,jsize):
        gnu.append(nu[i])
        
    csum=0
    for i in range(0,jsize):
        csum+=zeta*2*gamma**3*eta[i]/(nu[i]**2-gamma**2)

    
    c0=(zeta*gamma-zeta*gamma*Rn*bhg*bhg-csum)/bhw

    #0<n
    cn=[c0]
    for i in range(0,jsize):
        cn.append(zeta*2*gamma**2*nu[i]*eta[i]/(nu[i]**2-gamma**2)/bhw)

    #Large gzi
    gzi0=-zeta*Rn*bhg*bhg/bhw
    


    bw = heom_module.BathWrapper(
        MatV ,
        maxlevelbath,
        Phi=1.0,
        Theta_r0=-1j*0.5*zeta*gamma*gamma,
        Theta_cn=cn,
        Gzi_xx=gzi0,
        nu=gnu
    )

    return bw
