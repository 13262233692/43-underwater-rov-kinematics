use crate::dh::JOINT_COUNT;

const HEADER: u8 = 0xAA;
const FOOTER: u8 = 0x55;
const CMD_ID: u8 = 0x01;

fn angle_to_raw(angle_rad: f64) -> u16 {
    const RAW_MIN: f64 = 0.0;
    const RAW_MAX: f64 = 65535.0;
    const ANGLE_MIN: f64 = -3.1416;
    const ANGLE_MAX: f64 = 3.1416;
    let clamped = angle_rad.clamp(ANGLE_MIN, ANGLE_MAX);
    let normalized = (clamped - ANGLE_MIN) / (ANGLE_MAX - ANGLE_MIN);
    (normalized * (RAW_MAX - RAW_MIN) + RAW_MIN).round() as u16
}

fn compute_checksum(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

pub fn encode_joint_packet(joint_angles: &[f64; JOINT_COUNT], sequence: u32) -> Vec<u8> {
    let mut packet = Vec::with_capacity(24);
    packet.push(HEADER);
    packet.push(CMD_ID);
    packet.push(JOINT_COUNT as u8);
    packet.extend_from_slice(&sequence.to_le_bytes());

    for &angle in joint_angles.iter() {
        let raw = angle_to_raw(angle);
        packet.extend_from_slice(&raw.to_le_bytes());
    }

    let cksum = compute_checksum(&packet[1..]);
    packet.push(cksum);
    packet.push(FOOTER);

    packet
}

pub fn to_hex_string(packet: &[u8]) -> String {
    packet.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_angle_to_raw_center() {
        let raw = angle_to_raw(0.0);
        assert!((raw as i32 - 32768).abs() < 2);
    }

    #[test]
    fn test_angle_to_raw_min() {
        let raw = angle_to_raw(-3.1416);
        assert!(raw <= 1);
    }

    #[test]
    fn test_angle_to_raw_max() {
        let raw = angle_to_raw(3.1416);
        assert!(raw >= 65534);
    }

    #[test]
    fn test_packet_structure() {
        let angles = [0.0; JOINT_COUNT];
        let packet = encode_joint_packet(&angles, 0);
        assert_eq!(packet[0], HEADER);
        assert_eq!(packet[1], CMD_ID);
        assert_eq!(packet[2], JOINT_COUNT as u8);
        assert!(*packet.last().unwrap() == FOOTER);
        assert_eq!(packet.len(), 3 + 4 + JOINT_COUNT * 2 + 2);
    }
}
