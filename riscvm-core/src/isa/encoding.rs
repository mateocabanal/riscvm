//! Bitfields for the base instruction formats.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub(super) struct InstructionWord(pub u32);

pub(super) const fn sext(value: u32, bits: u32) -> i64 {
    let shift = 32 - bits;
    ((value << shift) as i32 >> shift) as i64
}

impl InstructionWord {
    pub const fn opcode(self) -> u32 {
        self.0 & 0x7f
    }
    pub const fn rd(self) -> u8 {
        ((self.0 >> 7) & 31) as u8
    }
    pub const fn rs1(self) -> u8 {
        ((self.0 >> 15) & 31) as u8
    }
    pub const fn rs2(self) -> u8 {
        ((self.0 >> 20) & 31) as u8
    }
    pub const fn funct3(self) -> u8 {
        ((self.0 >> 12) & 7) as u8
    }
    pub const fn funct7(self) -> u32 {
        self.0 >> 25
    }
    pub const fn funct6(self) -> u32 {
        self.0 >> 26
    }
    pub const fn shamt(self) -> u32 {
        (self.0 >> 20) & 63
    }
    pub const fn imm_i(self) -> i64 {
        (self.0 as i32 >> 20) as i64
    }
    pub const fn imm_s(self) -> i64 {
        sext((self.0 >> 25) << 5 | ((self.0 >> 7) & 31), 12)
    }
    pub const fn imm_b(self) -> i64 {
        sext(
            (self.0 >> 31) << 12
                | ((self.0 >> 7) & 1) << 11
                | ((self.0 >> 25) & 63) << 5
                | ((self.0 >> 8) & 15) << 1,
            13,
        )
    }
    pub const fn imm_u(self) -> i64 {
        (self.0 & 0xfffff000) as i32 as i64
    }
    pub const fn imm_j(self) -> i64 {
        sext(
            (self.0 >> 31) << 20
                | ((self.0 >> 12) & 255) << 12
                | ((self.0 >> 20) & 1) << 11
                | ((self.0 >> 21) & 1023) << 1,
            21,
        )
    }
}
