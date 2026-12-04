//! Instruction decoding, independent of CPU state.
mod compressed;
mod encoding;

use crate::cpu::RV64GCInstruction as I;
use crate::ram::{MemoryError, Ram};
use encoding::InstructionWord as W;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedInstruction {
    pub instruction: I,
    pub raw: u32,
    pub len: u8,
}

/// Decode an RV64 instruction. For compressed instructions only the low
/// halfword is significant. Longer instruction encodings are unsupported.
pub fn decode(raw: u32) -> DecodedInstruction {
    let (instruction, raw, len) = if raw & 3 != 3 {
        let raw = raw as u16;
        (compressed::decode(raw), u32::from(raw), 2)
    } else {
        (decode32(raw), raw, 4)
    };
    DecodedInstruction {
        instruction,
        raw,
        len,
    }
}

/// Read only the bytes required by the encoding; a compressed instruction
/// at the end of a mapping does not require a second mapped halfword.
pub fn fetch(ram: &Ram, pc: u64) -> Result<DecodedInstruction, MemoryError> {
    let lo = ram.read_halfword(pc)? as u32;
    let raw = if lo & 3 == 3 && lo & 0x1f != 0x1f {
        let hi = ram.read_halfword(pc.checked_add(2).ok_or(MemoryError::InvalidAddress(pc))?)?;
        lo | ((hi as u32) << 16)
    } else {
        lo
    };
    Ok(decode(raw))
}

fn decode32(raw: u32) -> I {
    let w = W(raw);
    let (rd, rs1, rs2) = (w.rd(), w.rs1(), w.rs2());
    let (f3, f7) = (w.funct3(), w.funct7());
    let illegal = I::IllegalInstruction(raw);
    match w.opcode() {
        0x03 => match f3 {
            0 => I::Lb(rd, rs1, w.imm_i()),
            1 => I::Lh(rd, rs1, w.imm_i()),
            2 => I::Lw(rd, rs1, w.imm_i()),
            3 => I::Ld(rd, rs1, w.imm_i()),
            4 => I::Lbu(rd, rs1, w.imm_i()),
            5 => I::Lhu(rd, rs1, w.imm_i()),
            6 => I::Lwu(rd, rs1, w.imm_i()),
            _ => illegal,
        },
        0x23 => match f3 {
            0 => I::Sb(rs1, rs2, w.imm_s()),
            1 => I::Sh(rs1, rs2, w.imm_s()),
            2 => I::Sw(rs1, rs2, w.imm_s()),
            3 => I::Sd(rs1, rs2, w.imm_s()),
            _ => illegal,
        },
        0x13 => match f3 {
            0 => I::Addi(rd, rs1, w.imm_i()),
            2 => I::Slti(rd, rs1, w.imm_i()),
            3 => I::Sltiu(rd, rs1, w.imm_i()),
            4 => I::Xori(rd, rs1, w.imm_i()),
            6 => I::Ori(rd, rs1, w.imm_i()),
            7 => I::Andi(rd, rs1, w.imm_i()),
            1 if w.funct6() == 0 => I::Slli(rd, rs1, w.shamt()),
            5 if w.funct6() == 0 => I::Srli(rd, rs1, w.shamt()),
            5 if w.funct6() == 0x10 => I::Srai(rd, rs1, w.shamt()),
            _ => illegal,
        },
        0x1b => match (f3, f7) {
            (0, _) => I::Addiw(rd, rs1, w.imm_i()),
            (1, 0) => I::Slliw(rd, rs1, rs2.into()),
            (5, 0) => I::Srliw(rd, rs1, rs2.into()),
            (5, 0x20) => I::Sraiw(rd, rs1, rs2.into()),
            _ => illegal,
        },
        0x33 => match (f7, f3) {
            (0, 0) => I::Add(rd, rs1, rs2),
            (0, 1) => I::Sll(rd, rs1, rs2),
            (0, 2) => I::Slt(rd, rs1, rs2),
            (0, 3) => I::Sltu(rd, rs1, rs2),
            (0, 4) => I::Xor(rd, rs1, rs2),
            (0, 5) => I::Srl(rd, rs1, rs2),
            (0, 6) => I::Or(rd, rs1, rs2),
            (0, 7) => I::And(rd, rs1, rs2),
            (0x20, 0) => I::Sub(rd, rs1, rs2),
            (0x20, 5) => I::Sra(rd, rs1, rs2),
            (1, 0) => I::Mul(rd, rs1, rs2),
            (1, 1) => I::Mulh(rd, rs1, rs2),
            (1, 2) => I::Mulhsu(rd, rs1, rs2),
            (1, 3) => I::Mulhu(rd, rs1, rs2),
            (1, 4) => I::Div(rd, rs1, rs2),
            (1, 5) => I::Divu(rd, rs1, rs2),
            (1, 6) => I::Rem(rd, rs1, rs2),
            (1, 7) => I::Remu(rd, rs1, rs2),
            _ => illegal,
        },
        0x3b => match (f7, f3) {
            (0, 0) => I::Addw(rd, rs1, rs2),
            (0, 1) => I::Sllw(rd, rs1, rs2),
            (0, 5) => I::Srlw(rd, rs1, rs2),
            (0x20, 0) => I::Subw(rd, rs1, rs2),
            (0x20, 5) => I::Sraw(rd, rs1, rs2),
            (1, 0) => I::Mulw(rd, rs1, rs2),
            (1, 4) => I::Divw(rd, rs1, rs2),
            (1, 5) => I::Divuw(rd, rs1, rs2),
            (1, 6) => I::Remw(rd, rs1, rs2),
            (1, 7) => I::Remuw(rd, rs1, rs2),
            _ => illegal,
        },
        0x63 => match f3 {
            0 => I::Beq(rs1, rs2, w.imm_b()),
            1 => I::Bne(rs1, rs2, w.imm_b()),
            4 => I::Blt(rs1, rs2, w.imm_b()),
            5 => I::Bge(rs1, rs2, w.imm_b()),
            6 => I::Bltu(rs1, rs2, w.imm_b()),
            7 => I::Bgeu(rs1, rs2, w.imm_b()),
            _ => illegal,
        },
        0x17 => I::Auipc(rd, w.imm_u()),
        0x37 => I::Lui(rd, w.imm_u()),
        0x6f => I::Jal(rd, w.imm_j()),
        0x67 if f3 == 0 => I::Jalr(rd, rs1, w.imm_i()),
        0x0f if f3 == 0 => I::Fence(((raw >> 20) & 15) as u8, ((raw >> 24) & 15) as u8),
        0x0f if raw == 0x0000100f => I::FenceI,
        0x73 => match raw {
            0x00000073 => I::Ecall,
            0x00100073 => I::Ebreak,
            _ => illegal, // CSR/privileged execution is not implemented.
        },
        0x2f => decode_atomic(w),
        0x07 => match f3 {
            2 => I::Flw(rd, rs1, w.imm_i()),
            3 => I::Fld(rd, rs1, w.imm_i()),
            _ => illegal,
        },
        0x27 => match f3 {
            2 => I::Fsw(rs1, rs2, w.imm_s()),
            3 => I::Fsd(rs1, rs2, w.imm_s()),
            _ => illegal,
        },
        0x43 | 0x47 | 0x4b | 0x4f if (raw >> 25) & 3 == 0 && valid_rm(f3) => {
            let rs3 = (raw >> 27) as u8;
            match w.opcode() {
                0x43 => I::Fmadds(rd, f3, rs1, rs2, rs3),
                0x47 => I::Fmsubs(rd, f3, rs1, rs2, rs3),
                0x4b => I::Fnmsubs(rd, f3, rs1, rs2, rs3),
                0x4f => I::Fnmadds(rd, f3, rs1, rs2, rs3),
                _ => unreachable!(),
            }
        }
        0x53 => decode_float(w),
        _ => illegal,
    }
}

fn decode_atomic(w: W) -> I {
    let (rd, rs1, rs2) = (w.rd(), w.rs1(), w.rs2());
    let funct5 = w.0 >> 27;
    // aq and rl are not implemented by the single-hart executor.
    match (w.funct3(), funct5) {
        (2, 2) if rs2 == 0 => I::Lrw(rd, rs1),
        (3, 2) if rs2 == 0 => I::Lrd(rd, rs1),
        (2, 3) => I::Scw(rd, rs1, rs2),
        (3, 3) => I::Scd(rd, rs1, rs2),
        (2, 0) => I::Amoaddw(rd, rs1, rs2),
        (3, 0) => I::Amoaddd(rd, rs1, rs2),
        (2, 1) => I::Amoswapw(rd, rs1, rs2),
        (3, 1) => I::Amoswapd(rd, rs1, rs2),
        (2, 4) => I::Amoxorw(rd, rs1, rs2),
        (3, 4) => I::Amoxord(rd, rs1, rs2),
        (2, 8) => I::Amoorw(rd, rs1, rs2),
        (3, 8) => I::Amoord(rd, rs1, rs2),
        (2, 12) => I::Amoandw(rd, rs1, rs2),
        (3, 12) => I::Amoandd(rd, rs1, rs2),
        (2, 16) => I::Amominw(rd, rs1, rs2),
        (3, 16) => I::Amomind(rd, rs1, rs2),
        (2, 20) => I::Amomaxw(rd, rs1, rs2),
        (3, 20) => I::Amomaxd(rd, rs1, rs2),
        (2, 24) => I::Amominuw(rd, rs1, rs2),
        (3, 24) => I::Amominud(rd, rs1, rs2),
        (2, 28) => I::Amomaxuw(rd, rs1, rs2),
        (3, 28) => I::Amomaxud(rd, rs1, rs2),
        _ => I::IllegalInstruction(w.0),
    }
}

fn valid_rm(rm: u8) -> bool {
    rm <= 4 || rm == 7
}

fn decode_float(w: W) -> I {
    let (rd, rs1, rs2, rm) = (w.rd(), w.rs1(), w.rs2(), w.funct3());
    match (w.funct7(), rm, rs2) {
        (0x00, _, _) if valid_rm(rm) => I::Fadds(rd, rm, rs1, rs2),
        (0x04, _, _) if valid_rm(rm) => I::Fsubs(rd, rm, rs1, rs2),
        (0x08, _, _) if valid_rm(rm) => I::Fmuls(rd, rm, rs1, rs2),
        (0x0c, _, _) if valid_rm(rm) => I::Fdivs(rd, rm, rs1, rs2),
        (0x2c, _, 0) if valid_rm(rm) => I::Fsqrts(rd, rm, rs1),
        (0x10, 0, _) => I::Fsgnjs(rd, rs1, rs2),
        (0x10, 1, _) => I::Fsgnjns(rd, rs1, rs2),
        (0x10, 2, _) => I::Fsgnjxs(rd, rs1, rs2),
        (0x11, 0, _) => I::Fsgnjd(rd, rs1, rs2),
        (0x14, 0, _) => I::Fmins(rd, rs1, rs2),
        (0x14, 1, _) => I::Fmaxs(rd, rs1, rs2),
        (0x60, _, 0) if valid_rm(rm) => I::Fcvtws(rd, rm, rs1),
        (0x60, _, 1) if valid_rm(rm) => I::Fcvtwus(rd, rm, rs1),
        (0x68, _, 0) if valid_rm(rm) => I::Fcvtsw(rd, rm, rs1),
        (0x68, _, 1) if valid_rm(rm) => I::Fcvtswu(rd, rm, rs1),
        (0x70, 0, 0) => I::Fmvxw(rd, rs1),
        (0x70, 1, 0) => I::Fclasss(rd, rs1),
        (0x78, 0, 0) => I::Fmvwx(rd, rs1),
        (0x71, 0, 0) => I::Fmvxd(rd, rs1),
        (0x50, 0, _) => I::Fles(rd, rs1, rs2),
        (0x50, 1, _) => I::Flts(rd, rs1, rs2),
        (0x50, 2, _) => I::Feqs(rd, rs1, rs2),
        (0x21, _, 0) if valid_rm(rm) => I::Fcvtds(rd, rm, rs1),
        _ => I::IllegalInstruction(w.0),
    }
}

#[cfg(test)]
mod tests;
