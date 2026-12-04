//! RV64C expands into the same semantic instruction enum as RV64I/M/A/F/D.
use super::encoding::sext;
use crate::cpu::RV64GCInstruction as I;

pub(super) fn decode(raw: u16) -> I {
    let b = u32::from(raw);
    let rd = ((b >> 7) & 31) as u8;
    let rs2 = ((b >> 2) & 31) as u8;
    let rp = 8 + ((b >> 7) & 7) as u8;
    let r2p = 8 + ((b >> 2) & 7) as u8;
    let ci = ((b >> 12) & 1) << 5 | ((b >> 2) & 31);
    let simm = sext(ci, 6);
    let lw = (((b >> 5) & 1) << 6 | ((b >> 10) & 7) << 3 | ((b >> 6) & 1) << 2) as i64;
    let ld = (((b >> 5) & 3) << 6 | ((b >> 10) & 7) << 3) as i64;
    let lwsp = (((b >> 2) & 3) << 6 | ((b >> 12) & 1) << 5 | ((b >> 4) & 7) << 2) as i64;
    let ldsp = (((b >> 2) & 7) << 6 | ((b >> 12) & 1) << 5 | ((b >> 5) & 3) << 3) as i64;
    let swsp = (((b >> 7) & 3) << 6 | ((b >> 9) & 15) << 2) as i64;
    let sdsp = (((b >> 7) & 7) << 6 | ((b >> 10) & 7) << 3) as i64;
    let illegal = I::IllegalInstruction(b);
    let nop = I::Addi(0, 0, 0);

    match (b & 3, b >> 13) {
        (0, 0) => {
            let imm = ((b >> 7) & 15) << 6
                | ((b >> 11) & 3) << 4
                | ((b >> 5) & 1) << 3
                | ((b >> 6) & 1) << 2;
            if imm == 0 {
                illegal
            } else {
                I::Addi(r2p, 2, imm as i64)
            }
        }
        (0, 1) => I::Fld(r2p, rp, ld),
        (0, 2) => I::Lw(r2p, rp, lw),
        (0, 3) => I::Ld(r2p, rp, ld),
        (0, 5) => I::Fsd(rp, r2p, ld),
        (0, 6) => I::Sw(rp, r2p, lw),
        (0, 7) => I::Sd(rp, r2p, ld),
        (1, 0) => {
            if rd == 0 || ci == 0 {
                nop
            } else {
                I::Addi(rd, rd, simm)
            }
        }
        (1, 1) if rd != 0 => I::Addiw(rd, rd, simm),
        (1, 2) => {
            if rd == 0 {
                nop
            } else {
                I::Addi(rd, 0, simm)
            }
        }
        (1, 3) if rd == 2 => {
            let imm = ((b >> 12) & 1) << 9
                | ((b >> 3) & 3) << 7
                | ((b >> 5) & 1) << 6
                | ((b >> 2) & 1) << 5
                | ((b >> 6) & 1) << 4;
            if imm == 0 {
                illegal
            } else {
                I::Addi(2, 2, sext(imm, 10))
            }
        }
        (1, 3) if ci != 0 => {
            if rd == 0 {
                nop
            } else {
                I::Lui(rd, simm << 12)
            }
        }
        (1, 4) => match (b >> 10) & 3 {
            0 => {
                if ci == 0 {
                    nop
                } else {
                    I::Srli(rp, rp, ci)
                }
            }
            1 => {
                if ci == 0 {
                    nop
                } else {
                    I::Srai(rp, rp, ci)
                }
            }
            2 => I::Andi(rp, rp, simm),
            3 => match ((b >> 12) & 1, (b >> 5) & 3) {
                (0, 0) => I::Sub(rp, rp, r2p),
                (0, 1) => I::Xor(rp, rp, r2p),
                (0, 2) => I::Or(rp, rp, r2p),
                (0, 3) => I::And(rp, rp, r2p),
                (1, 0) => I::Subw(rp, rp, r2p),
                (1, 1) => I::Addw(rp, rp, r2p),
                _ => illegal,
            },
            _ => unreachable!(),
        },
        (1, 5) => {
            let imm = ((b >> 12) & 1) << 11
                | ((b >> 8) & 1) << 10
                | ((b >> 9) & 3) << 8
                | ((b >> 6) & 1) << 7
                | ((b >> 7) & 1) << 6
                | ((b >> 2) & 1) << 5
                | ((b >> 11) & 1) << 4
                | ((b >> 3) & 7) << 1;
            I::Jal(0, sext(imm, 12))
        }
        (1, 6 | 7) => {
            let imm = ((b >> 12) & 1) << 8
                | ((b >> 5) & 3) << 6
                | ((b >> 2) & 1) << 5
                | ((b >> 10) & 3) << 3
                | ((b >> 3) & 3) << 1;
            let offset = sext(imm, 9);
            if b >> 13 == 6 {
                I::Beq(rp, 0, offset)
            } else {
                I::Bne(rp, 0, offset)
            }
        }
        (2, 0) => {
            if rd == 0 || ci == 0 {
                nop
            } else {
                I::Slli(rd, rd, ci)
            }
        }
        (2, 1) => I::Fld(rd, 2, ldsp),
        (2, 2) if rd != 0 => I::Lw(rd, 2, lwsp),
        (2, 3) if rd != 0 => I::Ld(rd, 2, ldsp),
        (2, 4) => match ((b >> 12) & 1, rd, rs2) {
            (0, 0, 0) => illegal,
            (0, _, 0) => I::Jalr(0, rd, 0),
            (0, 0, _) => nop,
            (0, _, _) => I::Add(rd, 0, rs2),
            (1, 0, 0) => I::Ebreak,
            (1, _, 0) => I::Jalr(1, rd, 0),
            (1, 0, _) => nop,
            (1, _, _) => I::Add(rd, rd, rs2),
            _ => unreachable!(),
        },
        (2, 5) => I::Fsd(2, rs2, sdsp),
        (2, 6) => I::Sw(2, rs2, swsp),
        (2, 7) => I::Sd(2, rs2, sdsp),
        _ => illegal,
    }
}
