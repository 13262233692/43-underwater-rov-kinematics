use nalgebra::{Matrix4, Vector3, UnitQuaternion, Isometry3};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct TargetPose {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub qx: f64,
    pub qy: f64,
    pub qz: f64,
    pub qw: f64,
}

impl TargetPose {
    pub fn to_isometry(&self) -> Isometry3<f64> {
        let rotation = UnitQuaternion::from_quaternion(
            nalgebra::Quaternion::from_vector(
                nalgebra::Vector4::new(self.qw, self.qx, self.qy, self.qz)
            )
        );
        Isometry3::from_parts(
            nalgebra::Translation3::new(self.x, self.y, self.z),
            rotation,
        )
    }

    pub fn to_homogeneous(&self) -> Matrix4<f64> {
        self.to_isometry().to_homogeneous()
    }
}

#[allow(dead_code)]
pub fn rotation_to_quaternion(rotation: &nalgebra::Rotation3<f64>) -> (f64, f64, f64, f64) {
    let q = UnitQuaternion::from_rotation_matrix(rotation);
    let v = q.as_ref().vector();
    (v[1], v[2], v[3], v[0])
}

pub fn position_error(current: &Vector3<f64>, target: &Vector3<f64>) -> Vector3<f64> {
    target - current
}

pub fn orientation_error(
    current_rotation: &nalgebra::Rotation3<f64>,
    target_rotation: &nalgebra::Rotation3<f64>,
) -> Vector3<f64> {
    let r_err = target_rotation * current_rotation.inverse();
    let angle = ((r_err[(0, 0)] + r_err[(1, 1)] + r_err[(2, 2)] - 1.0) / 2.0).acos();
    if angle.abs() < 1e-10 {
        return Vector3::zeros();
    }
    let axis = Vector3::new(
        r_err[(2, 1)] - r_err[(1, 2)],
        r_err[(0, 2)] - r_err[(2, 0)],
        r_err[(1, 0)] - r_err[(0, 1)],
    ).normalize();
    axis * angle
}
