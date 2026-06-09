use nalgebra::{Matrix4, Vector4};

#[derive(Debug, Clone, Copy)]
pub struct DhParams {
    pub a: f64,
    pub alpha: f64,
    pub d: f64,
    pub theta_offset: f64,
}

impl DhParams {
    pub fn new(a: f64, alpha: f64, d: f64, theta_offset: f64) -> Self {
        Self { a, alpha, d, theta_offset }
    }

    pub fn transformation(&self, theta: f64) -> Matrix4<f64> {
        let th = theta + self.theta_offset;
        let ct = th.cos();
        let st = th.sin();
        let ca = self.alpha.cos();
        let sa = self.alpha.sin();

        Matrix4::from_columns(&[
            Vector4::new(ct, st, 0.0, 0.0),
            Vector4::new(-st * ca, ct * ca, sa, 0.0),
            Vector4::new(st * sa, -ct * sa, ca, 0.0),
            Vector4::new(self.a * ct, self.a * st, self.d, 1.0),
        ])
    }
}

pub const JOINT_COUNT: usize = 7;

pub fn rov_7dof_dh() -> [DhParams; JOINT_COUNT] {
    [
        DhParams::new(0.000, -std::f64::consts::FRAC_PI_2, 0.340, 0.0),
        DhParams::new(0.000,  std::f64::consts::FRAC_PI_2, 0.000, 0.0),
        DhParams::new(0.000, -std::f64::consts::FRAC_PI_2, 0.400, 0.0),
        DhParams::new(0.000,  std::f64::consts::FRAC_PI_2, 0.000, 0.0),
        DhParams::new(0.000, -std::f64::consts::FRAC_PI_2, 0.400, 0.0),
        DhParams::new(0.000,  std::f64::consts::FRAC_PI_2, 0.000, 0.0),
        DhParams::new(0.000,  0.000,                       0.126, 0.0),
    ]
}

pub const JOINT_LIMITS: [(f64, f64); JOINT_COUNT] = [
    (-2.9671, 2.9671),
    (-2.0944, 2.0944),
    (-2.9671, 2.9671),
    (-2.0944, 2.0944),
    (-2.9671, 2.9671),
    (-2.0944, 2.0944),
    (-3.1416, 3.1416),
];
