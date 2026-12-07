# pragma once
#include <cmath>
#include <type_traits>

#include <cuda_runtime.h>

template<typename T>
__host__ __device__ __forceinline__ T hd_rhypot(T x, T y){
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same<T, float>::value) {
        return rhypotf(x, y);
    } else {
        return rhypot(x, y);
    }
#else
    return T(1) / std::hypot(x, y);
#endif
}

template<typename T>
__forceinline__ __host__ __device__ void gc_cartesian_vacuum_xdot(T B_x, T B_y, T B_z, T GradAbsB_x, T GradAbsB_y, T GradAbsB_z, T AbsB, T mu, T x, T y, T z, T v_par, 
    T* __restrict__ x_dot, T* __restrict__ y_dot, T* __restrict__ z_dot, T* __restrict__ v_par_dot, T charge, T mass){

    T half_v_perp2 = mu*AbsB;
    T fak1 = (v_par/AbsB); 
    T fak2 = (T(mass)/(T(charge)*pow(AbsB, 3)))*(half_v_perp2 + v_par*v_par);

    T BcrossGradAbsB_elt = B_y*GradAbsB_z - B_z*GradAbsB_y;
    x_dot[0] = fak1*B_x + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_z*GradAbsB_x - B_x*GradAbsB_z;
    y_dot[0] = fak1*B_y + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_x*GradAbsB_y - B_y*GradAbsB_x;
    z_dot[0] = fak1*B_z + fak2*BcrossGradAbsB_elt;
    v_par_dot[0] = -mu*(B_x*GradAbsB_x + B_y*GradAbsB_y + B_z*GradAbsB_z)/AbsB;
}



template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_vacuum_xdot(T modB, T dmodBds, T dmodBdtheta, T dmodBdzeta, T G, T iota, T mu, T v_par,
                                                T* __restrict__ s_dot, T* __restrict__ theta_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
                                                T mass, T inv_psi0_charge){


    T modB_inv_G = modB / G;

    T fak1 = mass*(v_par*v_par/modB + mu) * inv_psi0_charge;
    T zetadot = v_par*modB_inv_G;
    s_dot[0] = -dmodBdtheta*fak1;
    theta_dot[0] = dmodBds*fak1 + iota*zetadot;
    zeta_dot[0] = zetadot;
    v_par_dot[0] = -(iota*dmodBdtheta + dmodBdzeta)*mu*modB_inv_G;
}




template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota, T K, T dKdtheta, T dKdzeta,
                                            T mu, T x1, T x2, T v_par,
                                            T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
                                            T mass, T charge, T inv_psi0, T inv_psi0_charge){

    // General guiding center equations (mode='gc')
    // C = - m v|| K,zeta /|B| - q iota + m v|| G' / |B|
    // F = - m v|| K,theta /|B| + q + m v|| I' / |B|
    // D = (F G - C I) / iota

    T mass_vpar_modB = mass * v_par / modB;

    T C = mass_vpar_modB * (-dKdzeta  + dGdpsi) - charge * iota;
    T F = mass_vpar_modB * (-dKdtheta + dIdpsi) + charge ;
    T inv_D_iota = 1 / (F * G - C * I);

    T fak1 = mass_vpar_modB * v_par + mass * mu;

    // sdot = (I |B|,zeta - G |B|,theta) m (v||^2/|B| + mu) / (iota D psi0)
    T sdot = (I * dmodBdzeta - G * dmodBdtheta) * fak1 * inv_D_iota * inv_psi0;

    // tdot = ((G |B|,psi - K |B|,zeta) m (v||^2/|B| + mu) - C v|| |B|) / (iota D)
    T tdot = ((G * dmodBdpsi - K * dmodBdzeta) * fak1 - C * v_par * modB) * inv_D_iota;

    // zetadot = (F v|| |B| - (|B|,psi I - |B|,theta K) m (v||^2/|B| + mu)) / (iota D)
    T zetadot = (F * v_par * modB - (dmodBdpsi * I - dmodBdtheta * K) * fak1) * inv_D_iota;

    // v||dot = (C |B|,theta - F |B|,zeta) mu |B| / (iota D)
    T vpardot = (C * dmodBdtheta - F * dmodBdzeta) * mu * modB * inv_D_iota;

    T inv_s = hd_rhypot(x1, x2);
    x1_dot[0] = sdot*x1*inv_s - x2*tdot;
    x2_dot[0] = sdot*x2*inv_s + x1*tdot;
    zeta_dot[0] = zetadot;
    v_par_dot[0] = vpardot;
}



template<typename T>
__forceinline__ __device__ __host__ void gc_boozer_vacuum_saw_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota,
    T mu, T v_par, T saw_dphidpsi, T saw_dphidtheta, T saw_dphidzeta, T saw_alphadot_G, T saw_dalphadpsi_G, T saw_dalphadtheta_G,
    T* __restrict__ s_dot, T* __restrict__ theta_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
    T mass, T charge, T inv_psi0, T inv_psi0_charge){

    T vpar_over_modB = v_par / modB;
    T vpar_modB_over_G = v_par*modB / G;
    T fak1_over_q = mass * (v_par*vpar_over_modB + mu) / charge;

    T iota_minus_dalphadpsi_G = iota - saw_dalphadpsi_G;

    T sdot = (-dmodBdtheta*fak1_over_q + saw_dalphadtheta_G*vpar_modB_over_G - saw_dphidtheta) * inv_psi0;
    T tdot = (dmodBdpsi*fak1_over_q) + iota_minus_dalphadpsi_G*vpar_modB_over_G + saw_dphidpsi;

    s_dot[0] = sdot;
    theta_dot[0] = tdot;
    zeta_dot[0] = vpar_modB_over_G;
    v_par_dot[0] = -modB/(G*mass) * (mass*mu*(dmodBdzeta + saw_dalphadtheta_G*dmodBdpsi \
                + dmodBdtheta*iota_minus_dalphadpsi_G) + charge*(saw_alphadot_G \
                + saw_dalphadtheta_G*saw_dphidpsi + iota_minus_dalphadpsi_G*saw_dphidtheta + saw_dphidzeta)) \
                + vpar_over_modB * (dmodBdtheta*saw_dphidpsi - dmodBdpsi*saw_dphidtheta);
}

template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_nok_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota,
    T mu, T v_par, T* __restrict__ s_dot, T* __restrict theta_dot, T* __restrict zeta_dot, T* __restrict vpar_dot,
    T mass, T charge, T psi0){

    T v_perp2 = 2*mu*modB;
    T fak1 = mass*v_par*v_par/modB + mass*mu;
    T D = ((charge + mass*v_par*dIdpsi/modB)*G - (-charge*iota + mass*v_par*dGdpsi/modB)*I)/iota;
    T F = (charge + mass*v_par*dIdpsi/modB);
    T C = (-charge*iota + mass*v_par*dGdpsi/modB);

    s_dot[0] = (I*dmodBdzeta - G*dmodBdtheta)*fak1/(D*iota*psi0);
    theta_dot[0] = (G*dmodBdpsi*fak1 - (-charge*iota + mass*v_par*dGdpsi/modB)*v_par*modB)/(D*iota);
    zeta_dot[0] = ((charge + mass*v_par*dIdpsi/modB)*v_par*modB - dmodBdpsi*fak1*I)/(D*iota);
    vpar_dot[0] = modB*mu*(dmodBdtheta*C - dmodBdzeta*F)/(F*G-C*I);

}

template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_nok_saw_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota,
    T mu, T v_par, T saw_dphidpsi, T saw_dphidtheta, T saw_dphidzeta, T saw_alpha, T saw_alphadot, T saw_dalphadpsi, T saw_dalphadtheta, T saw_dalphadzeta,
    T* __restrict__ s_dot, T* __restrict__ theta_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
    T mass, T charge, T inv_psi0, T inv_psi0_charge){
    
    T vpar_over_modB = v_par / modB;
    T fak1 = mass*(v_par*vpar_over_modB + mu);
    T iota_minus_alpha_dGdpsi = iota - saw_alpha*dGdpsi;
    T alpha_dIdpsi = saw_alpha*dIdpsi;

    T denom = 1 / (charge*(G + I*iota_minus_alpha_dGdpsi + saw_alpha*G*dIdpsi)
            + mass*vpar_over_modB * (-dGdpsi*I + G*dIdpsi));

    T sdot = (-G*saw_dphidtheta*charge + I*saw_dphidzeta*charge + modB*charge*v_par*(saw_dalphadtheta*G-saw_dalphadzeta*I) + (-dmodBdtheta*G + dmodBdzeta*I)*fak1)*T(inv_psi0)*denom;
    T tdot = (G*charge*saw_dphidpsi + modB*charge*v_par*(-saw_dalphadpsi*G + iota_minus_alpha_dGdpsi) - dGdpsi*mass*v_par*v_par \
                    + dmodBdpsi*G*fak1)*denom;

        
    s_dot[0] = sdot;
    theta_dot[0] = tdot;
    T one_dalphadpsiI_alphadIdpsi = 1 + saw_dalphadpsi*I + alpha_dIdpsi;
    zeta_dot[0] = (-I*(dmodBdpsi*mass*mu + saw_dphidpsi*charge) + modB*charge*v_par*one_dalphadpsiI_alphadIdpsi \
                    + mass*v_par*vpar_over_modB * (modB*dIdpsi - dmodBdpsi*I))*denom;
    v_par_dot[0] = (modB*charge/mass * ( -mass*mu * (dmodBdzeta*one_dalphadpsiI_alphadIdpsi \
                    + dmodBdpsi*(saw_dalphadtheta*G - saw_dalphadzeta*I) + dmodBdtheta*(iota_minus_alpha_dGdpsi - saw_dalphadpsi*G)) \
                    - charge*(saw_alphadot*(G + I*iota_minus_alpha_dGdpsi + G*saw_alpha*dIdpsi) \
                    + (saw_dalphadtheta*G - saw_dalphadzeta*I)*saw_dphidpsi \
                    + (iota_minus_alpha_dGdpsi - saw_dalphadpsi*G)*saw_dphidtheta \
                    + one_dalphadpsiI_alphadIdpsi*saw_dphidzeta)) \
                    + charge*vpar_over_modB * ((dmodBdtheta*G - dmodBdzeta*I)*saw_dphidpsi \
                    + dmodBdpsi*(I*saw_dphidzeta - G*saw_dphidtheta)) \
                    + v_par*(mass*mu*(dmodBdtheta*dGdpsi - dmodBdzeta*dIdpsi) \
                    + charge*(saw_alphadot*(dGdpsi*I-G*dIdpsi) + dGdpsi*saw_dphidtheta - dIdpsi*saw_dphidzeta)))*denom;
}




template<typename T>
__forceinline__ __host__ __device__ void fo_cartesian_xdot(T x1, T x2, T x3, T v1, T v2, T v3, T B_r, T B_phi, T B_z,
    T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ x3_dot,
    T* __restrict__ v1_dot, T* __restrict__ v2_dot, T* __restrict__ v3_dot,
    T mass, T charge){

    // copy velocity to position derivs
    x1_dot[0] = v1;
    x2_dot[0] = v2;
    x3_dot[0] = v3;

    // compute velocity derivs
    T inv_r = hd_rhypot(x1, x2);
    T cos_phi = x1*inv_r;
    T sin_phi = x2*inv_r;
    T B_x = cos_phi * B_r - sin_phi * B_phi;
    T B_y = sin_phi * B_r + cos_phi * B_phi;

    T charge_over_mass = charge / mass;
    v1_dot[0] = charge_over_mass * (v2*B_z - v3*B_y);
    v2_dot[0] = charge_over_mass * (v3*B_x - v1*B_z);
    v3_dot[0] = charge_over_mass * (v1*B_y - v2*B_x);
}