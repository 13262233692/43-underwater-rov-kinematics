mod dh;
mod fk;
mod jacobian;
mod ik;
mod pose;
mod packet;
mod hydro;

use std::net::UdpSocket;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};
use dh::{rov_7dof_dh, JOINT_COUNT};
use hydro::{rov_link_hydro_params, rov_motor_params, compute_hydro_compensation, SEAWATER_DENSITY};
use ik::{solve_ik, IkConfig};
use packet::{encode_joint_ff_packet, to_hex_string};
use pose::TargetPose;

const CONTROL_HZ: u64 = 100;
const CONTROL_PERIOD_US: u64 = 1_000_000 / CONTROL_HZ;
const DT: f64 = 1.0 / CONTROL_HZ as f64;
const UDP_BIND: &str = "0.0.0.0:9820";
const UDP_TARGET: &str = "192.168.1.100:7788";

static TARGET_X: AtomicI32 = AtomicI32::new(0);
static TARGET_Y: AtomicI32 = AtomicI32::new(0);
static TARGET_Z: AtomicI32 = AtomicI32::new(0);
static TARGET_QX: AtomicI32 = AtomicI32::new(0);
static TARGET_QY: AtomicI32 = AtomicI32::new(0);
static TARGET_QZ: AtomicI32 = AtomicI32::new(0);
static TARGET_QW: AtomicI32 = AtomicI32::new(0);

const IQ_SCALE: f64 = 1_000_000.0;

fn f64_to_iq(v: f64) -> i32 {
    (v * IQ_SCALE).round() as i32
}

fn iq_to_f64(v: i32) -> f64 {
    v as f64 / IQ_SCALE
}

fn set_target(pose: &TargetPose) {
    TARGET_X.store(f64_to_iq(pose.x), Ordering::Relaxed);
    TARGET_Y.store(f64_to_iq(pose.y), Ordering::Relaxed);
    TARGET_Z.store(f64_to_iq(pose.z), Ordering::Relaxed);
    TARGET_QX.store(f64_to_iq(pose.qx), Ordering::Relaxed);
    TARGET_QY.store(f64_to_iq(pose.qy), Ordering::Relaxed);
    TARGET_QZ.store(f64_to_iq(pose.qz), Ordering::Relaxed);
    TARGET_QW.store(f64_to_iq(pose.qw), Ordering::Relaxed);
}

fn get_target() -> TargetPose {
    TargetPose {
        x:  iq_to_f64(TARGET_X.load(Ordering::Relaxed)),
        y:  iq_to_f64(TARGET_Y.load(Ordering::Relaxed)),
        z:  iq_to_f64(TARGET_Z.load(Ordering::Relaxed)),
        qx: iq_to_f64(TARGET_QX.load(Ordering::Relaxed)),
        qy: iq_to_f64(TARGET_QY.load(Ordering::Relaxed)),
        qz: iq_to_f64(TARGET_QZ.load(Ordering::Relaxed)),
        qw: iq_to_f64(TARGET_QW.load(Ordering::Relaxed)),
    }
}

fn command_listener(socket: &UdpSocket) {
    let mut buf = [0u8; 256];
    loop {
        match socket.recv_from(&mut buf) {
            Ok((len, _src)) => {
                if let Ok(pose) = serde_json::from_slice::<TargetPose>(&buf[..len]) {
                    set_target(&pose);
                }
            }
            Err(e) => {
                eprintln!("[CMD-RX] recv error: {}", e);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

fn control_loop(udp_out: &UdpSocket) {
    let dh = rov_7dof_dh();
    let hydro_params = rov_link_hydro_params();
    let motor_params = rov_motor_params();
    let ik_config = IkConfig::default();

    let mut q: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
    let mut q_prev: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
    let mut dq: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
    let mut dq_prev: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
    let mut ddq: [f64; JOINT_COUNT] = [0.0; JOINT_COUNT];
    let mut seq: u32 = 0;
    let mut first_tick = true;

    let period = Duration::from_micros(CONTROL_PERIOD_US);

    loop {
        let tick_start = Instant::now();

        let target = get_target();
        let target_h = target.to_homogeneous();

        let result = solve_ik(&dh, &target_h, &q, &ik_config);
        q = result.q;

        if !first_tick {
            for i in 0..JOINT_COUNT {
                dq[i] = (q[i] - q_prev[i]) / DT;
                ddq[i] = (dq[i] - dq_prev[i]) / DT;
            }
        } else {
            first_tick = false;
            dq = [0.0; JOINT_COUNT];
            ddq = [0.0; JOINT_COUNT];
        }

        let hydro = compute_hydro_compensation(
            &dh, &q, &dq, &ddq,
            &hydro_params, &motor_params, SEAWATER_DENSITY,
        );

        if result.singularity {
            eprintln!(
                "[CTL] SINGULARITY cond={:.1} truncated={} pos_err={:.6} rot_err={:.6}",
                result.condition_number, result.truncated_count,
                result.position_error, result.orientation_error
            );
        }

        if !result.converged && !result.singularity {
            eprintln!(
                "[CTL] IK not converged: pos_err={:.6} rot_err={:.6} iter={}",
                result.position_error, result.orientation_error, result.iterations
            );
        }

        let packet = encode_joint_ff_packet(&q, &hydro.feedforward_currents, seq);
        let hex = to_hex_string(&packet);

        if let Err(e) = udp_out.send_to(packet.as_slice(), UDP_TARGET) {
            eprintln!("[CTL] UDP send error: {}", e);
        }

        if seq % 100 == 0 {
            let max_ff = hydro.feedforward_currents.iter()
                .map(|c| c.abs())
                .fold(0.0_f64, f64::max);
            println!(
                "[CTL] seq={} ok={} sing={} cond={:.1} perr={:.6} rerr={:.6} ff_max={:.3}A q=[{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}] hex={}",
                seq, result.converged, result.singularity, result.condition_number,
                result.position_error, result.orientation_error, max_ff,
                q[0], q[1], q[2], q[3], q[4], q[5], q[6], hex
            );
        }

        q_prev = q;
        dq_prev = dq;
        seq = seq.wrapping_add(1);

        let elapsed = tick_start.elapsed();
        if elapsed < period {
            std::thread::sleep(period - elapsed);
        } else {
            eprintln!(
                "[CTL] OVERRUN: cycle took {}us > {}us",
                elapsed.as_micros(),
                period.as_micros()
            );
        }
    }
}

fn main() {
    println!("==============================================");
    println!("  ROV 7-DOF Kinematics Control Service");
    println!("  Control rate : {} Hz", CONTROL_HZ);
    println!("  IK solver    : SVD Truncation + Null-Space");
    println!("  Hydro        : Morison Drag+AddedMass FF");
    println!("  Seawater rho : {} kg/m3", SEAWATER_DENSITY);
    println!("  CMD listen   : {}", UDP_BIND);
    println!("  Motor target : {}", UDP_TARGET);
    println!("==============================================");

    let cmd_socket = UdpSocket::bind(UDP_BIND)
        .expect("Failed to bind command UDP socket");
    cmd_socket.set_nonblocking(true).ok();

    let ctl_socket = UdpSocket::bind("0.0.0.0:0")
        .expect("Failed to bind control UDP socket");

    let cmd_sock_clone = cmd_socket.try_clone()
        .expect("Failed to clone command socket");

    let cmd_thread = std::thread::Builder::new()
        .name("cmd-listener".into())
        .spawn(move || {
            command_listener(&cmd_sock_clone);
        })
        .expect("Failed to spawn command listener thread");

    control_loop(&ctl_socket);

    let _ = cmd_thread.join();
}
