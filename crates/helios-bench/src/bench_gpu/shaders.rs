//! Minimal hand-assembled SPIR-V compute, vertex, and fragment shaders for GPU benchmarks.

fn push_spv_inst(w: &mut Vec<u32>, opcode: u16, words: &[u32]) {
    w.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
    w.extend_from_slice(words);
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Minimal valid SPIR-V 1.0 compute shader (`layout(local_size_x = 1) in;`) that reads
/// `buf.data[gl_GlobalInvocationID.x]` from `set=0, binding=0` storage buffer and writes
/// `val * 2u + 7u` back in place.
pub(super) fn compute_double_plus_7_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 24, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[5, 16, u32::from_le_bytes(*b"main"), 0, 10]);
    push_spv_inst(&mut w, 16, &[16, 17, 1, 1, 1]);
    push_spv_inst(&mut w, 71, &[4, 6, 4]);
    push_spv_inst(&mut w, 72, &[5, 0, 35, 0]);
    push_spv_inst(&mut w, 71, &[5, 3]);
    push_spv_inst(&mut w, 71, &[7, 34, 0]);
    push_spv_inst(&mut w, 71, &[7, 33, 0]);
    push_spv_inst(&mut w, 71, &[10, 11, 28]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 21, &[3, 32, 0]);
    push_spv_inst(&mut w, 29, &[4, 3]);
    push_spv_inst(&mut w, 30, &[5, 4]);
    push_spv_inst(&mut w, 32, &[6, 2, 5]);
    push_spv_inst(&mut w, 59, &[6, 7, 2]);
    push_spv_inst(&mut w, 23, &[8, 3, 3]);
    push_spv_inst(&mut w, 32, &[9, 1, 8]);
    push_spv_inst(&mut w, 59, &[9, 10, 1]);
    push_spv_inst(&mut w, 43, &[3, 11, 0]);
    push_spv_inst(&mut w, 43, &[3, 12, 2]);
    push_spv_inst(&mut w, 43, &[3, 13, 7]);
    push_spv_inst(&mut w, 32, &[14, 1, 3]);
    push_spv_inst(&mut w, 32, &[15, 2, 3]);
    push_spv_inst(&mut w, 54, &[1, 16, 0, 2]);
    push_spv_inst(&mut w, 248, &[17]);
    push_spv_inst(&mut w, 65, &[14, 18, 10, 11]);
    push_spv_inst(&mut w, 61, &[3, 19, 18]);
    push_spv_inst(&mut w, 65, &[15, 20, 7, 11, 19]);
    push_spv_inst(&mut w, 61, &[3, 21, 20]);
    push_spv_inst(&mut w, 132, &[3, 22, 21, 12]);
    push_spv_inst(&mut w, 128, &[3, 23, 22, 13]);
    push_spv_inst(&mut w, 62, &[20, 23]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

/// Minimal valid SPIR-V 1.0 vertex shader emitting centered triangle `(-0.5,-0.5),(0.5,-0.5),(0.0,0.5)`.
pub(super) fn vert_centered_triangle_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 38, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[0, 27, 0x6E69_616D, 0, 7, 10]);
    push_spv_inst(&mut w, 71, &[5, 2]);
    push_spv_inst(&mut w, 72, &[5, 0, 11, 0]);
    push_spv_inst(&mut w, 71, &[10, 11, 42]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 22, &[3, 32]);
    push_spv_inst(&mut w, 23, &[4, 3, 4]);
    push_spv_inst(&mut w, 30, &[5, 4]);
    push_spv_inst(&mut w, 32, &[6, 3, 5]);
    push_spv_inst(&mut w, 59, &[6, 7, 3]);
    push_spv_inst(&mut w, 21, &[8, 32, 1]);
    push_spv_inst(&mut w, 32, &[9, 1, 8]);
    push_spv_inst(&mut w, 59, &[9, 10, 1]);
    push_spv_inst(&mut w, 21, &[11, 32, 0]);
    push_spv_inst(&mut w, 43, &[11, 12, 3]);
    push_spv_inst(&mut w, 23, &[13, 3, 2]);
    push_spv_inst(&mut w, 28, &[14, 13, 12]);
    push_spv_inst(&mut w, 32, &[15, 7, 14]);
    push_spv_inst(&mut w, 32, &[16, 7, 13]);
    push_spv_inst(&mut w, 32, &[17, 3, 4]);
    push_spv_inst(&mut w, 43, &[8, 18, 0]);
    push_spv_inst(&mut w, 43, &[3, 19, (-0.5f32).to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 20, 0.5f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 21, 0.0f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 22, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, 44, &[13, 23, 19, 19]);
    push_spv_inst(&mut w, 44, &[13, 24, 20, 19]);
    push_spv_inst(&mut w, 44, &[13, 25, 21, 20]);
    push_spv_inst(&mut w, 44, &[14, 26, 23, 24, 25]);
    push_spv_inst(&mut w, 54, &[1, 27, 0, 2]);
    push_spv_inst(&mut w, 248, &[28]);
    push_spv_inst(&mut w, 59, &[15, 29, 7]);
    push_spv_inst(&mut w, 62, &[29, 26]);
    push_spv_inst(&mut w, 61, &[8, 30, 10]);
    push_spv_inst(&mut w, 65, &[16, 31, 29, 30]);
    push_spv_inst(&mut w, 61, &[13, 32, 31]);
    push_spv_inst(&mut w, 81, &[3, 33, 32, 0]);
    push_spv_inst(&mut w, 81, &[3, 34, 32, 1]);
    push_spv_inst(&mut w, 80, &[4, 35, 33, 34, 21, 22]);
    push_spv_inst(&mut w, 65, &[17, 36, 7, 18]);
    push_spv_inst(&mut w, 62, &[36, 35]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

/// Minimal valid SPIR-V 1.0 fragment shader outputting solid green `(0.0, 1.0, 0.0, 1.0)` to `location=0`.
pub(super) fn frag_solid_green_spirv() -> Vec<u8> {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 13, 0];
    push_spv_inst(&mut w, 17, &[1]);
    push_spv_inst(&mut w, 14, &[0, 1]);
    push_spv_inst(&mut w, 15, &[4, 10, 0x6E69_616D, 0, 6]);
    push_spv_inst(&mut w, 16, &[10, 7]);
    push_spv_inst(&mut w, 71, &[6, 30, 0]);
    push_spv_inst(&mut w, 19, &[1]);
    push_spv_inst(&mut w, 33, &[2, 1]);
    push_spv_inst(&mut w, 22, &[3, 32]);
    push_spv_inst(&mut w, 23, &[4, 3, 4]);
    push_spv_inst(&mut w, 32, &[5, 3, 4]);
    push_spv_inst(&mut w, 59, &[5, 6, 3]);
    push_spv_inst(&mut w, 43, &[3, 7, 0.0f32.to_bits()]);
    push_spv_inst(&mut w, 43, &[3, 8, 1.0f32.to_bits()]);
    push_spv_inst(&mut w, 44, &[4, 9, 7, 8, 7, 8]);
    push_spv_inst(&mut w, 54, &[1, 10, 0, 2]);
    push_spv_inst(&mut w, 248, &[11]);
    push_spv_inst(&mut w, 62, &[6, 9]);
    push_spv_inst(&mut w, 253, &[]);
    push_spv_inst(&mut w, 56, &[]);
    words_to_le_bytes(&w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_spirv_shaders_have_valid_headers_and_word_alignment() {
        for (name, bytes) in [
            ("compute", compute_double_plus_7_spirv()),
            ("vert", vert_centered_triangle_spirv()),
            ("frag", frag_solid_green_spirv()),
        ] {
            assert!(bytes.len() >= 20, "{name} shader too short");
            assert_eq!(bytes.len() % 4, 0, "{name} shader not 4-byte aligned");
            let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            let bound = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
            assert_eq!(magic, 0x0723_0203, "{name} bad SPIR-V magic");
            assert_eq!(version, 0x0001_0000, "{name} bad SPIR-V version");
            assert!(bound > 0, "{name} zero ID bound");
        }
    }
}
