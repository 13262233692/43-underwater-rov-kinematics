use crate::dh::JOINT_COUNT;

const HEADER: u8 = 0xAA;
const FOOTER: u8 = 0x55;
const CMD_JOINT_ONLY: u8 = 0x01;
const CMD_JOINT_WITH_FF: u8 = 0x02;

const CURRENT_SCALE: f64 = 1000.0;

fn angle_to_raw(angle_rad: f64) -> u16 {
    const RAW_MIN: f64 = 0.0;
    const RAW_MAX: f64 = 65535.0;
    const ANGLE_MIN: f64 = -3.1416;
    const ANGLE_MAX: f64 = 3.1416;
    let clamped = angle_rad.clamp(ANGLE_MIN, ANGLE_MAX);
    let normalized = (clamped - ANGLE_MIN) / (ANGLE_MAX - ANGLE_MIN);
    (normalized * (RAW_MAX - RAW_MIN) + RAW_MIN).round() as u16
}

fn current_to_raw(current_a: f64) -> i16 {
    let scaled = (current_a * CURRENT_SCALE).round() as i32;
    scaled.clamp(-32767, 32767) as i16
}

fn compute_checksum(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

pub fn encode_joint_packet(joint_angles: &[f64; JOINT_COUNT], sequence: u32) -> Vec<u8> {
    let mut packet = Vec::with_capacity(24);
    packet.push(HEADER);
    packet.push(CMD_JOINT_ONLY);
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

pub fn encode_joint_ff_packet(
    joint_angles: &[f64; JOINT_COUNT],
    feedforward_currents: &[f64; JOINT_COUNT],
    sequence: u32,
) -> Vec<u8> {
    let mut packet = Vec::with_capacity(40);
    packet.push(HEADER);
    packet.push(CMD_JOINT_WITH_FF);
    packet.push(JOINT_COUNT as u8);
    packet.extend_from_slice(&sequence.to_le_bytes());

    for &angle in joint_angles.iter() {
        let raw = angle_to_raw(angle);
        packet.extend_from_slice(&raw.to_le_bytes());
    }

    for &current in feedforward_currents.iter() {
        let raw = current_to_raw(current);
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
    fn test_current_to_raw_positive() {
        let raw = current_to_raw(1.5);
        assert_eq!(raw, 1500i16);
    }

    #[test]
    fn test_current_to_raw_negative() {
        let raw = current_to_raw(-2.5);
        assert_eq!(raw, -2500i16);
    }

    #[test]
    fn test_current_to_raw_clamp() {
        let raw = current_to_raw(100.0);
        assert_eq!(raw, 32767i16);
    }

    #[test]
    fn test_packet_structure() {
        let angles = [0.0; JOINT_COUNT];
        let packet = encode_joint_packet(&angles, 0);
        assert_eq!(packet[0], HEADER);
        assert_eq!(packet[1], CMD_JOINT_ONLY);
        assert_eq!(packet[2], JOINT_COUNT as u8);
        assert!(*packet.last().unwrap() == FOOTER);
        assert_eq!(packet.len(), 3 + 4 + JOINT_COUNT * 2 + 2);
    }

    #[test]
    fn test_ff_packet_structure() {
        let angles = [0.0; JOINT_COUNT];
        let currents = [0.0; JOINT_COUNT];
        let packet = encode_joint_ff_packet(&angles, &currents, 42);
        assert_eq!(packet[0], HEADER);
        assert_eq!(packet[1], CMD_JOINT_WITH_FF);
        assert_eq!(packet[2], JOINT_COUNT as u8);
        assert!(*packet.last().unwrap() == FOOTER);
        assert_eq!(packet.len(), 3 + 4 + JOINT_COUNT * 2 + JOINT_COUNT * 2 + 2);
    }

    #[test]
    fn test_ff_packet_current_fields() {
        let angles = [0.0; JOINT_COUNT];
        let mut currents = [0.0; JOINT_COUNT];
        currents[0] = 1.234;
        currents[3] = -5.678;
        let packet = encode_joint_ff_packet(&angles, &currents, 0);

        let current_offset = 3 + 4 + JOINT_COUNT * 2;
        let raw_0 = i16::from_le_bytes([packet[current_offset], packet[current_offset + 1]]);
        let raw_3 = i16::from_le_bytes([packet[current_offset + 6], packet[current_offset + 7]]);
        assert_eq!(raw_0, 1234i16);
        assert_eq!(raw_3, -5678i16);
    }
}
