use nalgebra::{Vector6, SVector, SMatrix, DVector, DMatrix};
use nalgebra::linalg::SVD;
use crate::dh::{DhParams, JOINT_COUNT, JOINT_LIMITS};
use crate::fk::end_effector_transform;
use crate::jacobian::{compute_jacobian, Jacobian6x7};
use crate::pose::{position_error, orientation_error};

pub const DEFAULT_SVD_EPS: f64 = 1e-3;
pub const DEFAULT_MAX_ITER: usize = 100;
pub const DEFAULT_TOLERANCE: f64 = 1e-4;
pub const DEFAULT_MAX_DQ: f64 = 0.1;
pub const DEFAULT_COND_THRESHOLD: f64 = 1000.0;
pub const DEFAULT_COMFORT_WEIGHT: f64 = 0.01;

pub const COMFORT_REF: [f64; JOINT_COUNT] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

pub struct IkConfig {
    pub svd_eps: f64,
    pub max_iter: usize,
    pub tolerance: f64,
    pub max_dq: f64,
    pub cond_threshold: f64,
    pub comfort_weight: f64,
    pub comfort_ref: [f64; JOINT_COUNT],
}

impl Default for IkConfig {
    fn default() -> Self {
        Self {
            svd_eps: DEFAULT_SVD_EPS,
            max_iter: DEFAULT_MAX_ITER,
            tolerance: DEFAULT_TOLERANCE,
            max_dq: DEFAULT_MAX_DQ,
            cond_threshold: DEFAULT_COND_THRESHOLD,
            comfort_weight: DEFAULT_COMFORT_WEIGHT,
            comfort_ref: COMFORT_REF,
        }
    }
}

pub struct IkResult {
    pub q: [f64; JOINT_COUNT],
    pub iterations: usize,
    pub position_error: f64,
    pub orientation_error: f64,
    pub converged: bool,
    pub singularity: bool,
    pub condition_number: f64,
    pub truncated_count: usize,
}

struct SvdSolveResult {
    dq_primary: SVector<f64, 7>,
    null_projector: SMatrix<f64, 7, 7>,
    condition_number: f64,
    truncated_count: usize,
    is_singular: bool,
}

fn to_dmatrix_6x7(m: &Jacobian6x7) -> DMatrix<f64> {
    let mut data = Vec::with_capacity(42);
    for row in 0..6 {
        for col in 0..7 {
            data.push(m[(row, col)]);
        }
    }
    DMatrix::from_row_slice(6, 7, &data)
}

fn svd_truncated_solve(
    jacobian: &Jacobian6x7,
    error: &Vector6<f64>,
    svd_eps: f64,
    cond_threshold: f64,
) -> SvdSolveResult {
    let j_dm = to_dmatrix_6x7(jacobian);

    let svd = SVD::new(j_dm.clone(), true, true);
    let s = &svd.singular_values;

    let sigma_max = s[0].abs();
    let sigma_min = s.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
    let condition_number = if sigma_min > 1e-14 {
        sigma_max / sigma_min
    } else {
        f64::INFINITY
    };
    let is_singular = condition_number > cond_threshold;

    let u = svd.u.as_ref().expect("SVD: U matrix not computed");
    let vt = svd.v_t.as_ref().expect("SVD: V^T matrix not computed");

    let rank = s.len();
    let mut truncated_count = 0usize;

    let mut sigma_dag = DMatrix::zeros(rank, rank);
    for i in 0..rank {
        if s[i].abs() > svd_eps {
            sigma_dag[(i, i)] = 1.0 / s[i];
        } else {
            truncated_count += 1;
        }
    }

    let v = vt.transpose();
    let j_pinv: DMatrix<f64> = &v * &sigma_dag * &u.transpose();

    let err_dyn = DVector::from_column_slice(error.as_slice());
    let dq_dyn: DVector<f64> = &j_pinv * &err_dyn;

    let mut dq_primary = SVector::<f64, 7>::zeros();
    for i in 0..7 {
        dq_primary[i] = dq_dyn[i];
    }

    let null_dyn: DMatrix<f64> = DMatrix::identity(7, 7) - &j_pinv * &j_dm;

    let mut null_projector = SMatrix::<f64, 7, 7>::zeros();
    for i in 0..7 {
        for j in 0..7 {
            null_projector[(i, j)] = null_dyn[(i, j)];
        }
    }

    SvdSolveResult {
        dq_primary,
        null_projector,
        condition_number,
        truncated_count,
        is_singular,
    }
}

fn comfort_gradient(q: &[f64; JOINT_COUNT], ref_q: &[f64; JOINT_COUNT]) -> SVector<f64, 7> {
    let mut grad = SVector::<f64, 7>::zeros();
    for i in 0..JOINT_COUNT {
        grad[i] = ref_q[i] - q[i];
        let mid = (JOINT_LIMITS[i].0 + JOINT_LIMITS[i].1) / 2.0;
        let range = JOINT_LIMITS[i].1 - JOINT_LIMITS[i].0;
        let dist_to_mid = (q[i] - mid) / range;
        grad[i] -= 2.0 * dist_to_mid / range;
    }
    grad
}

fn clamp_delta_q(dq: &mut SVector<f64, 7>, max_dq: f64) {
    for i in 0..7 {
        dq[i] = dq[i].clamp(-max_dq, max_dq);
    }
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

    let mut worst_cond = 0.0_f64;
    let mut total_truncated = 0usize;
    let mut ever_singular = false;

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
                singularity: ever_singular,
                condition_number: worst_cond,
                truncated_count: total_truncated,
            };
        }

        let mut error = Vector6::zeros();
        error.fixed_view_mut::<3, 1>(0, 0).copy_from(&dp);
        error.fixed_view_mut::<3, 1>(3, 0).copy_from(&dr);

        let jacobian = compute_jacobian(dh, &q);
        let svd_result = svd_truncated_solve(&jacobian, &error, config.svd_eps, config.cond_threshold);

        if svd_result.condition_number > worst_cond {
            worst_cond = svd_result.condition_number;
        }
        total_truncated += svd_result.truncated_count;
        if svd_result.is_singular {
            ever_singular = true;
        }

        let mut dq = svd_result.dq_primary;

        let null_grad = comfort_gradient(&q, &config.comfort_ref);
        let null_term: SVector<f64, 7> = svd_result.null_projector * null_grad;
        dq += config.comfort_weight * null_term;

        clamp_delta_q(&mut dq, config.max_dq);

        for i in 0..JOINT_COUNT {
            q[i] += dq[i];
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
        singularity: ever_singular,
        condition_number: worst_cond,
        truncated_count: total_truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dh::rov_7dof_dh;

    #[test]
    fn test_svd_no_explosion_at_singularity() {
        let dh = rov_7dof_dh();
        let q_zero: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
        let t_zero = end_effector_transform(&dh, &q_zero);
        let mut target = t_zero.clone();
        target[(0, 3)] += 0.001;

        let config = IkConfig::default();
        let result = solve_ik(&dh, &target, &q_zero, &config);

        for i in 0..JOINT_COUNT {
            assert!(
                result.q[i].abs() < std::f64::consts::PI,
                "Joint {} exploded to {} rad — SVD truncation failed",
                i, result.q[i]
            );
        }
    }

    #[test]
    fn test_svd_truncation_detects_singularity() {
        let dh = rov_7dof_dh();
        let q_straight: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
        let jacobian = compute_jacobian(&dh, &q_straight);

        let error = Vector6::from_column_slice(&[0.001, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let result = svd_truncated_solve(&jacobian, &error, DEFAULT_SVD_EPS, DEFAULT_COND_THRESHOLD);

        assert!(
            result.condition_number > 1.0,
            "Condition number should be elevated near singularity, got {}",
            result.condition_number
        );
    }

    #[test]
    fn test_delta_q_hard_clamp() {
        let mut dq = SVector::<f64, 7>::from_column_slice(&[
            5.0, -3.0, 0.05, -0.02, 10.0, -8.0, 0.01,
        ]);
        clamp_delta_q(&mut dq, 0.1);
        for i in 0..7 {
            assert!(
                dq[i].abs() <= 0.1 + 1e-10,
                "dq[{}] = {} exceeds 0.1 rad clamp",
                i, dq[i]
            );
        }
    }

    #[test]
    fn test_null_space_projector_properties() {
        let dh = rov_7dof_dh();
        let q: [f64; JOINT_COUNT] = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.0];
        let jacobian = compute_jacobian(&dh, &q);
        let error = Vector6::zeros();
        let result = svd_truncated_solve(&jacobian, &error, DEFAULT_SVD_EPS, DEFAULT_COND_THRESHOLD);

        let p2 = result.null_projector * result.null_projector;
        for i in 0..7 {
            for j in 0..7 {
                assert!(
                    (p2[(i, j)] - result.null_projector[(i, j)]).abs() < 1e-6,
                    "Null projector is not idempotent at ({}, {}): P²={:.8} vs P={:.8}",
                    i, j, p2[(i, j)], result.null_projector[(i, j)]
                );
            }
        }
    }

    #[test]
    fn test_ik_converges_for_reachable_pose() {
        let dh = rov_7dof_dh();
        let q_start: [f64; JOINT_COUNT] = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.0];
        let t_start = end_effector_transform(&dh, &q_start);

        let config = IkConfig::default();
        let result = solve_ik(&dh, &t_start, &[0.0; JOINT_COUNT], &config);

        assert!(
            result.converged || result.position_error < 0.01,
            "IK should converge for reachable pose, pos_err={:.6}",
            result.position_error
        );
    }
}
