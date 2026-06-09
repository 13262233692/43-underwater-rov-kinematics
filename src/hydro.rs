use nalgebra::{Vector3, Matrix4};
use crate::dh::{DhParams, JOINT_COUNT};
use crate::fk::forward_kinematics;

pub const SEAWATER_DENSITY: f64 = 1025.0;

#[derive(Debug, Clone, Copy)]
pub struct LinkHydroParams {
    pub length: f64,
    pub diameter: f64,
    pub cd: f64,
    pub ca: f64,
    pub com_offset: f64,
}

impl LinkHydroParams {
    pub fn projected_area(&self) -> f64 {
        self.diameter * self.length
    }

    pub fn volume(&self) -> f64 {
        std::f64::consts::PI * self.diameter * self.diameter / 4.0 * self.length
    }
}

pub fn rov_link_hydro_params() -> [LinkHydroParams; JOINT_COUNT] {
    [
        LinkHydroParams { length: 0.340, diameter: 0.120, cd: 1.2, ca: 1.0, com_offset: 0.170 },
        LinkHydroParams { length: 0.080, diameter: 0.100, cd: 1.2, ca: 1.0, com_offset: 0.040 },
        LinkHydroParams { length: 0.400, diameter: 0.100, cd: 1.2, ca: 1.0, com_offset: 0.200 },
        LinkHydroParams { length: 0.080, diameter: 0.080, cd: 1.2, ca: 1.0, com_offset: 0.040 },
        LinkHydroParams { length: 0.400, diameter: 0.080, cd: 1.2, ca: 1.0, com_offset: 0.200 },
        LinkHydroParams { length: 0.080, diameter: 0.060, cd: 1.2, ca: 1.0, com_offset: 0.040 },
        LinkHydroParams { length: 0.126, diameter: 0.060, cd: 1.2, ca: 1.0, com_offset: 0.063 },
    ]
}

pub struct MotorParams {
    pub torque_constant: f64,
    pub gear_ratio: f64,
    pub max_current: f64,
}

pub fn rov_motor_params() -> [MotorParams; JOINT_COUNT] {
    [
        MotorParams { torque_constant: 0.08,  gear_ratio: 160.0, max_current: 30.0 },
        MotorParams { torque_constant: 0.08,  gear_ratio: 160.0, max_current: 30.0 },
        MotorParams { torque_constant: 0.06,  gear_ratio: 120.0, max_current: 25.0 },
        MotorParams { torque_constant: 0.06,  gear_ratio: 120.0, max_current: 25.0 },
        MotorParams { torque_constant: 0.04,  gear_ratio: 100.0, max_current: 20.0 },
        MotorParams { torque_constant: 0.04,  gear_ratio: 100.0, max_current: 20.0 },
        MotorParams { torque_constant: 0.03,  gear_ratio: 80.0,  max_current: 15.0 },
    ]
}

pub fn torque_to_current(torque: f64, motor: &MotorParams) -> f64 {
    let current = torque / (motor.torque_constant * motor.gear_ratio);
    current.clamp(-motor.max_current, motor.max_current)
}

fn compute_link_com_positions(
    dh: &[DhParams; JOINT_COUNT],
    q: &[f64; JOINT_COUNT],
    hydro: &[LinkHydroParams; JOINT_COUNT],
) -> [Vector3<f64>; JOINT_COUNT] {
    let transforms = forward_kinematics(dh, q);
    let mut com_positions = [Vector3::zeros(); JOINT_COUNT];

    for i in 0..JOINT_COUNT {
        let t_i = if i == 0 {
            Matrix4::identity()
        } else {
            transforms[i - 1]
        };
        let z_i = t_i.fixed_view::<3, 1>(0, 2).into_owned();
        let p_i = t_i.fixed_view::<3, 1>(0, 3).into_owned();
        com_positions[i] = p_i + z_i * hydro[i].com_offset;
    }

    com_positions
}

fn compute_com_jacobians(
    dh: &[DhParams; JOINT_COUNT],
    q: &[f64; JOINT_COUNT],
    com_positions: &[Vector3<f64>; JOINT_COUNT],
) -> [[Vector3<f64>; JOINT_COUNT]; JOINT_COUNT] {
    let transforms = forward_kinematics(dh, q);
    let mut jacobians = [[Vector3::zeros(); JOINT_COUNT]; JOINT_COUNT];

    for link_idx in 0..JOINT_COUNT {
        for joint_idx in 0..=link_idx {
            let t_j = if joint_idx == 0 {
                Matrix4::identity()
            } else {
                transforms[joint_idx - 1]
            };
            let z_j = t_j.fixed_view::<3, 1>(0, 2).into_owned();
            let p_j = t_j.fixed_view::<3, 1>(0, 3).into_owned();
            jacobians[link_idx][joint_idx] = z_j.cross(&(com_positions[link_idx] - p_j));
        }
    }

    jacobians
}

pub struct HydroCompensation {
    pub drag_torques: [f64; JOINT_COUNT],
    pub added_mass_torques: [f64; JOINT_COUNT],
    #[allow(dead_code)]
    pub total_torques: [f64; JOINT_COUNT],
    pub feedforward_currents: [f64; JOINT_COUNT],
}

pub fn compute_hydro_compensation(
    dh: &[DhParams; JOINT_COUNT],
    q: &[f64; JOINT_COUNT],
    dq: &[f64; JOINT_COUNT],
    ddq: &[f64; JOINT_COUNT],
    hydro: &[LinkHydroParams; JOINT_COUNT],
    motors: &[MotorParams; JOINT_COUNT],
    rho: f64,
) -> HydroCompensation {
    let com_positions = compute_link_com_positions(dh, q, hydro);
    let com_jacobians = compute_com_jacobians(dh, q, &com_positions);

    let mut drag_torques = [0.0; JOINT_COUNT];
    let mut added_mass_torques = [0.0; JOINT_COUNT];

    for link_idx in 0..JOINT_COUNT {
        let mut v_com = Vector3::zeros();
        let mut a_com = Vector3::zeros();
        for joint_idx in 0..=link_idx {
            v_com += com_jacobians[link_idx][joint_idx] * dq[joint_idx];
            a_com += com_jacobians[link_idx][joint_idx] * ddq[joint_idx];
        }

        let lp = &hydro[link_idx];
        let v_norm = v_com.norm();

        let f_drag = if v_norm > 1e-12 {
            -0.5 * rho * lp.cd * lp.projected_area() * v_norm * v_com
        } else {
            Vector3::zeros()
        };

        let f_added_mass = -rho * lp.ca * lp.volume() * a_com;

        for joint_idx in 0..=link_idx {
            let j_col = com_jacobians[link_idx][joint_idx];
            drag_torques[joint_idx] += j_col.dot(&f_drag);
            added_mass_torques[joint_idx] += j_col.dot(&f_added_mass);
        }
    }

    let mut total_torques = [0.0; JOINT_COUNT];
    let mut feedforward_currents = [0.0; JOINT_COUNT];
    for i in 0..JOINT_COUNT {
        total_torques[i] = drag_torques[i] + added_mass_torques[i];
        feedforward_currents[i] = torque_to_current(total_torques[i], &motors[i]);
    }

    HydroCompensation {
        drag_torques,
        added_mass_torques,
        total_torques,
        feedforward_currents,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dh::rov_7dof_dh;

    #[test]
    fn test_morison_drag_opposes_motion() {
        let dh = rov_7dof_dh();
        let hydro = rov_link_hydro_params();
        let motors = rov_motor_params();
        let q = [0.0; JOINT_COUNT];
        let dq = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let ddq = [0.0; JOINT_COUNT];

        let result = compute_hydro_compensation(&dh, &q, &dq, &ddq, &hydro, &motors, SEAWATER_DENSITY);

        assert!(
            result.drag_torques[0] < 0.0,
            "Drag on joint 0 should oppose motion (dq>0), got {}",
            result.drag_torques[0]
        );
    }

    #[test]
    fn test_morison_added_mass_opposes_acceleration() {
        let dh = rov_7dof_dh();
        let hydro = rov_link_hydro_params();
        let motors = rov_motor_params();
        let q = [0.0; JOINT_COUNT];
        let dq = [0.0; JOINT_COUNT];
        let ddq = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let result = compute_hydro_compensation(&dh, &q, &dq, &ddq, &hydro, &motors, SEAWATER_DENSITY);

        assert!(
            result.added_mass_torques[0] < 0.0,
            "Added mass on joint 0 should oppose acceleration (ddq>0), got {}",
            result.added_mass_torques[0]
        );
    }

    #[test]
    fn test_zero_velocity_zero_drag() {
        let dh = rov_7dof_dh();
        let hydro = rov_link_hydro_params();
        let motors = rov_motor_params();
        let q = [0.0; JOINT_COUNT];
        let dq = [0.0; JOINT_COUNT];
        let ddq = [0.0; JOINT_COUNT];

        let result = compute_hydro_compensation(&dh, &q, &dq, &ddq, &hydro, &motors, SEAWATER_DENSITY);

        for i in 0..JOINT_COUNT {
            assert!(
                result.drag_torques[i].abs() < 1e-10,
                "Zero velocity should produce zero drag torque on joint {}, got {}",
                i, result.drag_torques[i]
            );
            assert!(
                result.added_mass_torques[i].abs() < 1e-10,
                "Zero acceleration should produce zero added mass torque on joint {}, got {}",
                i, result.added_mass_torques[i]
            );
        }
    }

    #[test]
    fn test_current_clamping() {
        let motor = MotorParams { torque_constant: 0.08, gear_ratio: 160.0, max_current: 30.0 };
        let big_torque = 1000.0;
        let current = torque_to_current(big_torque, &motor);
        assert!(
            current <= 30.0,
            "Current should be clamped to max, got {}",
            current
        );
    }

    #[test]
    fn test_drag_scales_with_velocity_squared() {
        let dh = rov_7dof_dh();
        let hydro = rov_link_hydro_params();
        let motors = rov_motor_params();
        let q = [0.0; JOINT_COUNT];
        let ddq = [0.0; JOINT_COUNT];

        let dq_slow = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let dq_fast = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let result_slow = compute_hydro_compensation(&dh, &q, &dq_slow, &ddq, &hydro, &motors, SEAWATER_DENSITY);
        let result_fast = compute_hydro_compensation(&dh, &q, &dq_fast, &ddq, &hydro, &motors, SEAWATER_DENSITY);

        let ratio = result_fast.drag_torques[0] / result_slow.drag_torques[0];
        assert!(
            (ratio - 4.0).abs() < 0.1,
            "Doubling velocity should quadruple drag torque, got ratio {}",
            ratio
        );
    }
}
