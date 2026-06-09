use nalgebra::{SMatrix, Matrix4};
use crate::dh::{DhParams, JOINT_COUNT};
use crate::fk::forward_kinematics;

pub type Jacobian6x7 = SMatrix<f64, 6, 7>;

pub fn compute_jacobian(dh: &[DhParams; JOINT_COUNT], q: &[f64; JOINT_COUNT]) -> Jacobian6x7 {
    let transforms = forward_kinematics(dh, q);

    let p_e = transforms[JOINT_COUNT - 1].fixed_view::<3, 1>(0, 3).into_owned();

    let mut jacobian = Jacobian6x7::zeros();

    for i in 0..JOINT_COUNT {
        let t_i = if i == 0 {
            Matrix4::identity()
        } else {
            transforms[i - 1]
        };

        let z_i = t_i.fixed_view::<3, 1>(0, 2).into_owned();
        let p_i = t_i.fixed_view::<3, 1>(0, 3).into_owned();

        let linear = z_i.cross(&(p_e - p_i));
        let angular = z_i;

        jacobian.fixed_view_mut::<3, 1>(0, i).copy_from(&linear);
        jacobian.fixed_view_mut::<3, 1>(3, i).copy_from(&angular);
    }

    jacobian
}
