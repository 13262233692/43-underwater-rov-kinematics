use nalgebra::Matrix4;
use crate::dh::{DhParams, JOINT_COUNT};

pub fn forward_kinematics(dh: &[DhParams; JOINT_COUNT], q: &[f64; JOINT_COUNT]) -> [Matrix4<f64>; JOINT_COUNT] {
    let mut transforms = [Matrix4::identity(); JOINT_COUNT];
    let mut cumulative = Matrix4::identity();

    for i in 0..JOINT_COUNT {
        cumulative *= dh[i].transformation(q[i]);
        transforms[i] = cumulative;
    }

    transforms
}

pub fn end_effector_transform(dh: &[DhParams; JOINT_COUNT], q: &[f64; JOINT_COUNT]) -> Matrix4<f64> {
    let transforms = forward_kinematics(dh, q);
    transforms[JOINT_COUNT - 1]
}
