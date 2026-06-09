use nalgebra::{Vector6, SVector, Matrix6};
use crate::dh::{DhParams, JOINT_COUNT, JOINT_LIMITS};
use crate::fk::end_effector_transform;
use crate::jacobian::{compute_jacobian, Jacobian6x7};
use crate::pose::{position_error, orientation_error};

pub const DEFAULT_DAMPING: f64 = 0.01;
pub const DEFAULT_MAX_ITER: usize = 100;
pub const DEFAULT_TOLERANCE: f64 = 1e-4;
pub const DEFAULT_STEP_SCALE: f64 = 0.5;

pub struct IkConfig {
    pub damping: f64,
    pub max_iter: usize,
    pub tolerance: f64,
    pub step_scale: f64,
}

impl Default for IkConfig {
    fn default() -> Self {
        Self {
            damping: DEFAULT_DAMPING,
            max_iter: DEFAULT_MAX_ITER,
            tolerance: DEFAULT_TOLERANCE,
            step_scale: DEFAULT_STEP_SCALE,
        }
    }
}

pub struct IkResult {
    pub q: [f64; JOINT_COUNT],
    pub iterations: usize,
    pub position_error: f64,
    pub orientation_error: f64,
    pub converged: bool,
}

fn damped_least_squares(
    jacobian: &Jacobian6x7,
    error: &Vector6<f64>,
    lambda: f64,
) -> SVector<f64, 7> {
    let jt = jacobian.transpose();
    let jjt: Matrix6<f64> = jacobian * jt;
    let damping_matrix = Matrix6::identity() * (lambda * lambda);
    let regularized = jjt + damping_matrix;
    let inverted = regularized
        .try_inverse()
        .unwrap_or_else(Matrix6::identity);
    let tmp: SVector<f64, 6> = inverted * error;
    jt * tmp
}

fn clamp_joints(q: &mut [f64; JOINT_COUNT]) {
    for i in 0..JOINT_COUNT {
        q[i] = q[i].clamp(JOINT_LIMITS[i].0, JOINT_LIMITS[i].1);
    }
}

pub fn solve_ik(
    dh: &[DhParams; JOINT_COUNT],
    target_homogeneous: &nalgebra::Matrix4<f64>,
    q_init: &[f64; JOINT_COUNT],
    config: &IkConfig,
) -> IkResult {
    let mut q = *q_init;
    let target_pos = target_homogeneous.fixed_view::<3, 1>(0, 3).into_owned();
    let target_rot = nalgebra::Rotation3::from_matrix(
        &target_homogeneous.fixed_view::<3, 3>(0, 0).into_owned()
    );

    for iter in 0..config.max_iter {
        let t_current = end_effector_transform(dh, &q);
        let current_pos = t_current.fixed_view::<3, 1>(0, 3).into_owned();
        let current_rot = nalgebra::Rotation3::from_matrix(
            &t_current.fixed_view::<3, 3>(0, 0).into_owned()
        );

        let dp = position_error(&current_pos, &target_pos);
        let dr = orientation_error(&current_rot, &target_rot);

        let pos_err_norm = dp.norm();
        let rot_err_norm = dr.norm();

        if pos_err_norm < config.tolerance && rot_err_norm < config.tolerance {
            return IkResult {
                q,
                iterations: iter,
                position_error: pos_err_norm,
                orientation_error: rot_err_norm,
                converged: true,
            };
        }

        let mut error = Vector6::zeros();
        error.fixed_view_mut::<3, 1>(0, 0).copy_from(&dp);
        error.fixed_view_mut::<3, 1>(3, 0).copy_from(&dr);

        let jacobian = compute_jacobian(dh, &q);
        let dq = damped_least_squares(&jacobian, &error, config.damping);

        for i in 0..JOINT_COUNT {
            q[i] += config.step_scale * dq[i];
        }

        clamp_joints(&mut q);
    }

    let t_final = end_effector_transform(dh, &q);
    let final_pos = t_final.fixed_view::<3, 1>(0, 3).into_owned();
    let final_rot = nalgebra::Rotation3::from_matrix(
        &t_final.fixed_view::<3, 3>(0, 0).into_owned()
    );
    let dp = position_error(&final_pos, &target_pos);
    let dr = orientation_error(&final_rot, &target_rot);

    IkResult {
        q,
        iterations: config.max_iter,
        position_error: dp.norm(),
        orientation_error: dr.norm(),
        converged: false,
    }
}
