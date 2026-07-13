"""Nosé-Hoover chain thermostat and MTTK barostat operators.
Nosé-Hoover链温控器和MTTK气压调节器算子。

Implements:
- Nosé-Hoover chain thermostat for NVT control
- MTTK NPT barostat for simultaneous T and P control
"""

from .base import Ensemble, Operator
import cupy as cp
from ..constants import Constants
from ..state import MTTKBarostatExtension, NHThermostatExtension
from .barostat_work import build_static_external_work, build_target_stress_tensor

"""
Nosé-Hoover chain update:
p_chain[j] ← exp(−ξ[j+1]) · (p_chain[j] + Δt·g_j) · exp(−ξ[j+1])

Thermostat (NVT):          Barostat (NPT):
eta, p_eta, Q              xi, p_xi, R
p (atomic momenta)         box_p (cell momenta)
sum(p^2/m)                 sum(box_p^2)/W
dof * kT (3NkT)            cell_dof * kT (9kT)
"""

FOURTH_ORDER_COEFFS = (
    1 / (2 - 2 ** (1 / 3)),
    -(2 ** (1 / 3)) / (2 - 2 ** (1 / 3)),
    1 / (2 - 2 ** (1 / 3)),
)


class MTTKNPTBarostatOp(Operator):
    """MTTK (Martyna-Tobias-Tuckerman-Klein) anisotropic barostat.
    MTTK各向异性气压调节器。
    """
    required_extensions = ("mttk_barostat",)
    modifies = ("mttk_barostat",)

    def __init__(self, config, pchain=3, ploop=1):
        self.config = config
        self.pchain = pchain  # Nosé-Hoover chain length
        self.ploop = ploop  # number of subloops for 4th-order integrator

    def extend_state(self, state, context):
        """Extend state with barostat variables.
        用气压调节器变量扩展状态。
        state: requires
            - p: atomic momenta, (N,3)                         [amu*A/ps]
            - box: cell vectors, (3,3)                         [A]
            ------------------------------- extend:
            - xi: barostat chain positions, (pchain,)          [unitless]
            - p_xi: barostat chain momenta, (pchain,)          [eV*ps]
            - R: barostat chain masses, (pchain,)              [eV*ps^2]
            - box_p: active component momenta, (P,)            [eV*ps]
            - W: active component masses, (P,)                 [eV*ps^2]
            -------------------------------------------
        context: provides
            - target stress components in eV/Angstrom^3
            - kB
        """
        if state.has_extension("mttk_barostat"):
            barostat = state.get_extension("mttk_barostat", required=True)
            if (
                barostat.components != self.config.components
                or barostat.component_taus != self.config.component_taus
                or barostat.pressure_dof != self.config.pressure_dof
            ):
                raise ValueError(
                    "Existing barostat extension does not match "
                    "BarostatConfig"
                )
            if context.target_stress_is_static:
                expected_target = build_target_stress_tensor(
                    context.target_stress,
                    self.config.components,
                )
                if (
                    barostat.reference_target_stress is None
                    or not cp.allclose(
                        barostat.reference_target_stress,
                        expected_target,
                    )
                ):
                    raise ValueError(
                        "Existing barostat extension has incompatible "
                        "static target stress"
                    )
            elif barostat.reference_target_stress is not None:
                raise ValueError(
                    "Existing barostat extension has incompatible "
                    "scheduled target stress"
                )
            return

        self.config.validate(state, context)
        kT = Constants.kB * context.target_temp  # eV
        component_taus = cp.asarray(self.config.component_taus, dtype=float)
        W = (state.N + 1) * kT * component_taus**2
        box_p = cp.zeros(len(self.config.components))
        R = cp.zeros(self.pchain + 1)  # barostat chain masses
        chain_tau = float(cp.min(component_taus))
        R[:-1] = kT * chain_tau**2
        R[-1] = 1.0  # dummy mass for last chain
        xi = cp.zeros(self.pchain + 1)  # barostat chain positions
        p_xi = cp.zeros(self.pchain + 1)  # barostat chain momenta
        work = None
        if context.target_stress_is_static:
            work = build_static_external_work(
                state.box,
                context.target_stress,
                self.config.components,
            )

        barostat = MTTKBarostatExtension(
            W=W,
            box_p=box_p,
            R=R,
            xi=xi,
            p_xi=p_xi,
            components=self.config.components,
            component_taus=self.config.component_taus,
            pressure_dof=self.config.pressure_dof,
            reference_box=work.reference_box if work is not None else None,
            reference_volume=work.reference_volume if work is not None else None,
            reference_target_stress=(
                work.target_stress if work is not None else None
            ),
            reference_hydrostatic_pressure=(
                work.hydrostatic_pressure if work is not None else None
            ),
            reference_deviatoric_sigma=(
                work.deviatoric_sigma if work is not None else None
            ),
        )
        state.register_extension(barostat)

    def apply(self, state, context, dt):
        """Apply barostat update with 4th-order integration.
        应用4阶积分的气压调节器更新。
        """
        # 4th-order loop
        for _ in range(self.ploop):
            for coeff in FOURTH_ORDER_COEFFS:
                dt_sub = coeff * dt / self.ploop
                self._integrate_step(state, context, dt_sub)

    def _integrate_step(self, state, context, dt):
        """Execute one sub-step of barostat integration.
        执行气压调节器积分的一个子步。
        """
        dt2 = dt / 2
        dt4 = dt / 4
        barostat = state.get_extension("mttk_barostat", required=True)

        # ---- backward half (reverse order) ----
        for j in reversed(range(self.pchain)):
            self._integrate_p_xi_j(state, context, j, dt2, dt4)

        # ---- update xi ----
        barostat.xi += dt * barostat.p_xi / barostat.R

        # ---- scale momenta ----
        barostat.box_p *= cp.exp(-dt * barostat.p_xi[0] / barostat.R[0])

        # ---- forward half ----
        for j in range(self.pchain):
            self._integrate_p_xi_j(state, context, j, dt2, dt4)

    def _integrate_p_xi_j(self, state, context, j, dt2, dt4):
        """Integrate barostat chain momentum at position j.
        在位置j积分气压调节器链的动量。
        """
        barostat = state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * context.target_temp  # eV
        barostat.p_xi[j] *= cp.exp(
            -dt4 * barostat.p_xi[j + 1] / barostat.R[j + 1]
        )
        if j == 0:
            g_j = (
                cp.sum(barostat.box_p**2 / barostat.W)
                - barostat.pressure_dof * kT
            )
        else:
            g_j = (
                barostat.p_xi[j - 1] ** 2 / barostat.R[j - 1] - kT
            )
        barostat.p_xi[j] += dt2 * g_j
        barostat.p_xi[j] *= cp.exp(
            -dt4 * barostat.p_xi[j + 1] / barostat.R[j + 1]
        )


class NoseHooverChainThermostatOp(Operator):
    """Nosé-Hoover chain thermostat for constant temperature.
    用于恒定温度的Nosé-Hoover链温控器。
    """
    required_extensions = ("nh_thermostat",)
    modifies = ("p", "nh_thermostat")

    def __init__(self, t_tau, tchain=3, tloop=1):
        self.t_tau = t_tau
        self.tchain = tchain
        self.tloop = tloop

    def extend_state(self, state, context):
        """Extend state with thermostat variables.
        用温控器变量扩展状态。
        requires:
            - p: atomic momenta, (N,3)
            - masses: atomic masses, (N,)

        extends:
            - eta: thermostat chain positions, (tchain,)         # [unitless]
            - p_eta: thermostat chain momenta, (tchain,)         # [eV*ps]
            - Q: thermostat chain masses, (tchain,)              # [eV*ps^2]
        """
        tdof = context.particle_dof(state)
        expected = self._make_extension(
            Q=None,
            eta=None,
            p_eta=None,
            context=context,
            particle_dof=tdof,
        )
        if state.has_extension("nh_thermostat"):
            thermostat = state.get_extension("nh_thermostat", required=True)
            if not thermostat.configure_same_as(expected):
                raise ValueError(
                    "Existing thermostat extension does not match "
                    "NoseHooverChainThermostatOp configuration"
                )
            return

        kT = Constants.kB * context.target_temp

        Q = cp.zeros(self.tchain + 1)
        Q[0] = tdof * kT * self.t_tau**2
        Q[1:-1] = kT * self.t_tau**2
        Q[-1] = 1.0

        eta = cp.zeros(self.tchain + 1)
        p_eta = cp.zeros(self.tchain + 1)

        thermostat = self._make_extension(
            Q=Q,
            eta=eta,
            p_eta=p_eta,
            context=context,
            particle_dof=tdof,
        )
        state.register_extension(thermostat)

    def _make_extension(self, Q, eta, p_eta, context, particle_dof):
        return NHThermostatExtension(
            Q=Q,
            eta=eta,
            p_eta=p_eta,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=context.target_temp,
            particle_dof=particle_dof,
        )

    def apply(self, state, context, dt):
        """Apply thermostat update with 4th-order integration.
        应用4阶积分的温控器更新。
        """
        for _ in range(self.tloop):
            for coeff in FOURTH_ORDER_COEFFS:
                dt_sub = coeff * dt / self.tloop
                self._integrate_step(state, context, dt_sub)

    def _integrate_step(self, state, context, dt):
        """Execute one sub-step of thermostat integration.
        执行温控器积分的一个子步。
        """
        dt2 = dt / 2
        dt4 = dt / 4
        ke_current = cp.sum(state.p**2 / state.m[:, None]) * Constants.mv2_to_e  # eV
        # ---- backward half ----
        for j in reversed(range(self.tchain)):
            self._integrate_p_eta_j(state, context, ke_current, j, dt2, dt4)

        # ---- update eta ----
        thermostat = state.get_extension("nh_thermostat", required=True)
        thermostat.eta += dt * thermostat.p_eta / thermostat.Q

        # ---- scale atomic momenta, and so kinetic energy changed ----
        exp_factor = cp.exp(-dt * thermostat.p_eta[0] / thermostat.Q[0])
        ke_current *= exp_factor**2
        state.p *= exp_factor

        # ---- forward half ----
        for j in range(self.tchain):
            self._integrate_p_eta_j(state, context, ke_current, j, dt2, dt4)

    def _integrate_p_eta_j(self, state, context, ke_current, j, dt2, dt4):
        """Integrate thermostat chain momentum at position j.
        在位置j积分温控器链的动量。
        """
        kT = Constants.kB * context.target_temp
        thermostat = state.get_extension("nh_thermostat", required=True)
        thermostat.p_eta[j] *= cp.exp(
            -dt4 * thermostat.p_eta[j + 1] / thermostat.Q[j + 1]
        )
        # j=0: coupled to atomic momentum; j>0: coupled to previous chain level
        if j == 0:
            tdof = context.particle_dof(state)
            g_j = ke_current - tdof * kT
        else:
            g_j = (
                thermostat.p_eta[j - 1] ** 2 / thermostat.Q[j - 1] - kT
            )  # eV

        thermostat.p_eta[j] += dt2 * g_j  # eV*ps
        thermostat.p_eta[j] *= cp.exp(
            -dt4 * thermostat.p_eta[j + 1] / thermostat.Q[j + 1]
        )
