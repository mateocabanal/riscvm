use super::*;
use crate::cpu::RV64GC;
use crate::ram::MemoryRegion;

#[test]
fn register_and_immediate_decoding() {
    assert_eq!(decode(0x00a282b3).instruction, I::Add(5, 5, 10));
    assert_eq!(decode(0xfff28293).instruction, I::Addi(5, 5, -1));
    assert_eq!(decode(0xfff2b293).instruction, I::Sltiu(5, 5, -1));
    assert_eq!(decode(0x02d61393).instruction, I::Slli(7, 12, 45));
    assert_eq!(decode(0x42d65393).instruction, I::Srai(7, 12, 45));
    assert_eq!(decode(0x800002b7).instruction, I::Lui(5, -2147483648));
    assert_eq!(decode(0x000e1283).instruction, I::Lh(5, 28, 0));
    assert_eq!(decode(0x00016283).instruction, I::Lwu(5, 2, 0));
}

#[test]
fn branch_and_jump_offset_boundaries() {
    for (raw, offset) in [
        (0x00000063, 0),
        (0x7e000fe3, 4094),
        (0x80000063, -4096),
        (0xfe000fe3, -2),
    ] {
        assert_eq!(decode(raw).instruction, I::Beq(0, 0, offset));
    }
    for (raw, offset) in [
        (0x0000006f, 0),
        (0x7ffff06f, 1048574),
        (0x8000006f, -1048576),
        (0xfffff06f, -2),
    ] {
        assert_eq!(decode(raw).instruction, I::Jal(0, offset));
    }
}

#[test]
fn compressed_normalization_and_reserved_encodings() {
    for (raw, expected) in [
        (0x0001, I::Addi(0, 0, 0)),
        (0x0285, I::Addi(5, 5, 1)),
        (0x12fd, I::Addi(5, 5, -1)),
        (0x429d, I::Addi(5, 0, 7)),
        (0x829a, I::Add(5, 0, 6)),
        (0x929a, I::Add(5, 5, 6)),
        (0x8282, I::Jalr(0, 5, 0)),
        (0x9282, I::Jalr(1, 5, 0)),
        (0x9082, I::Jalr(1, 1, 0)),
        (0x9002, I::Ebreak),
        (0xa001, I::Jal(0, 0)),
        (0xc001, I::Beq(8, 0, 0)),
        (0xe001, I::Bne(8, 0, 0)),
        (0x0000, I::IllegalInstruction(0)),
        (0x2001, I::IllegalInstruction(0x2001)),
        (0x4002, I::IllegalInstruction(0x4002)),
        (0x6002, I::IllegalInstruction(0x6002)),
        (0x8002, I::IllegalInstruction(0x8002)),
    ] {
        let decoded = decode(0xffff0000 | raw);
        assert_eq!(
            decoded,
            DecodedInstruction {
                instruction: expected,
                raw,
                len: 2
            }
        );
    }
}

#[test]
fn reject_reserved_fields() {
    for raw in [
        0x08001013, 0x0200101b, 0x00001067, 0x00002063, 0x1010202f, 0x00005053, 0x00006053,
        0x0000001f,
    ] {
        assert_eq!(
            decode(raw).instruction,
            I::IllegalInstruction(raw),
            "{raw:08x}"
        );
    }
    assert_eq!(
        decode(0x00002063).instruction,
        I::IllegalInstruction(0x00002063)
    );
}

#[test]
fn atomic_and_float_subfields() {
    assert_eq!(decode(0x100322af).instruction, I::Lrw(5, 6));
    assert_eq!(decode(0x160332af).instruction, I::Lrd(5, 6));
    assert_eq!(decode(0x207302d3).instruction, I::Fsgnjs(5, 6, 7));
    assert_eq!(decode(0x207312d3).instruction, I::Fsgnjns(5, 6, 7));
    assert_eq!(decode(0x207322d3).instruction, I::Fsgnjxs(5, 6, 7));
    assert_eq!(decode(0xc01302d3).instruction, I::Fcvtwus(5, 0, 6));
    assert_eq!(decode(0x00033287).instruction, I::Fld(5, 6, 0));
}

#[test]
fn compressed_fetch_at_mapping_boundary() {
    let mut ram = Ram::new();
    ram.add_region(MemoryRegion::new(0, 2, vec![0x85, 0x02]))
        .unwrap();
    assert_eq!(fetch(&ram, 0).unwrap().instruction, I::Addi(5, 5, 1));
    ram.add_region(MemoryRegion::new(2, 2, vec![0x93, 0x02]))
        .unwrap();
    assert!(fetch(&ram, 2).is_err());
}

#[test]
fn mixed_width_execution_and_x0() {
    let mut cpu = RV64GC::new();
    // C.ADDI x5,1; ADDI x0,x0,1; C.ADDI x5,1
    cpu.load_bin(vec![0x85, 0x02, 0x13, 0x00, 0x10, 0x00, 0x85, 0x02]);
    cpu.step();
    assert_eq!(cpu.registers[32], 2);
    cpu.step();
    assert_eq!(cpu.registers[0], 0);
    assert_eq!(cpu.registers[32], 6);
    cpu.step();
    assert_eq!(cpu.registers[5], 2);
    assert_eq!(cpu.registers[32], 8);
}

#[test]
fn compressed_jalr_link_and_aliased_target() {
    let mut cpu = RV64GC::new();
    cpu.load_bin(vec![0x82, 0x90]); // C.JALR x1
    cpu.registers[1] = 0x101;
    cpu.step();
    assert_eq!(cpu.registers[1], 2);
    assert_eq!(cpu.registers[32], 0x100);
}

#[test]
fn taken_and_untaken_branches() {
    let mut cpu = RV64GC::new();
    // BEQ x0,x0,0 must not subtract 4 and underflow in debug builds.
    cpu.load_bin(0x00000063u32.to_le_bytes().to_vec());
    cpu.step();
    assert_eq!(cpu.registers[32], 0);
    I::Bne(0, 0, -4096).execute_with_len(&mut cpu, 4);
    assert_eq!(cpu.registers[32], 4);
}

// Cross-checked with llvm-mc -triple=riscv64 -mattr=+m,+a,+f,+d,+c -show-encoding.
#[test]
fn compressed_immediate_layout_boundaries() {
    for (raw, expected) in [
        (0x1fe8, I::Addi(10, 2, 1020)),
        (0x7101, I::Addi(2, 2, -512)),
        (0x5de8, I::Lw(10, 11, 124)),
        (0x7de8, I::Ld(10, 11, 248)),
        (0xdde8, I::Sw(11, 10, 124)),
        (0xfde8, I::Sd(11, 10, 248)),
        (0x3de8, I::Fld(10, 11, 248)),
        (0xbde8, I::Fsd(11, 10, 248)),
        (0x557e, I::Lw(10, 2, 252)),
        (0x757e, I::Ld(10, 2, 504)),
        (0xdfaa, I::Sw(2, 10, 252)),
        (0xffaa, I::Sd(2, 10, 504)),
        (0x357e, I::Fld(10, 2, 504)),
        (0xbfaa, I::Fsd(2, 10, 504)),
        (0xd101, I::Beq(10, 0, -256)),
        (0xed7d, I::Bne(10, 0, 254)),
        (0xb001, I::Jal(0, -2048)),
        (0xaffd, I::Jal(0, 2046)),
    ] {
        assert_eq!(decode(raw).instruction, expected, "{raw:04x}");
    }
}

// Original opcode recognition fixtures, now exercised through the actual decoder.
macro_rules! assert_decodes {
    ($raw:expr, $expected:pat) => {{
        let raw: u32 = $raw;
        let decoded = decode(raw);
        assert!(
            matches!(decoded.instruction, $expected),
            "encoding {:#010x}: expected {}, got {:?}",
            raw,
            stringify!($expected),
            decoded.instruction
        );
    }};
}

#[test]
fn base_and_extensions_opcode_fixtures() {
    assert_decodes!(0x00a282b3, I::Add(..));
    assert_decodes!(0x00500013, I::Addi(..));
    assert_decodes!(0x00123297, I::Auipc(..));
    assert_decodes!(0x0052a293, I::Slti(..));
    assert_decodes!(0x0052b293, I::Sltiu(..));
    assert_decodes!(0x0052c293, I::Xori(..));
    assert_decodes!(0x2142e293, I::Ori(..));
    assert_decodes!(0x0051fb93, I::Andi(..));
    assert_decodes!(0x02d61393, I::Slli(..));
    assert_decodes!(0x02d65393, I::Srli(..));
    assert_decodes!(0x42d65393, I::Srai(..));
    assert_decodes!(0x405302b3, I::Sub(..));
    assert_decodes!(0x019192b3, I::Sll(..));
    assert_decodes!(0x00f696b3, I::Sll(..));
    assert_decodes!(0x0191a2b3, I::Slt(..));
    assert_decodes!(0x0191b2b3, I::Sltu(..));
    assert_decodes!(0x001d4fb3, I::Xor(..));
    assert_decodes!(0x0191d2b3, I::Srl(..));
    assert_decodes!(0x4191d2b3, I::Sra(..));
    assert_decodes!(0x0191e2b3, I::Or(..));
    assert_decodes!(0x0191f2b3, I::And(..));
    assert_decodes!(0x00000073, I::Ecall);
    assert_decodes!(0x00100073, I::Ebreak);
    assert_decodes!(0x000e0283, I::Lb(..));
    assert_decodes!(0x000e1283, I::Lh(..));
    assert_decodes!(0x000e2283, I::Lw(..));
    assert_decodes!(0x000e4283, I::Lbu(..));
    assert_decodes!(0x000e5283, I::Lhu(..));
    assert_decodes!(0x005e0023, I::Sb(..));
    assert_decodes!(0x005e1023, I::Sh(..));
    assert_decodes!(0x005e2023, I::Sw(..));
    assert_decodes!(0x00400c6f, I::Jal(..));
    assert_decodes!(0x00428c67, I::Jalr(..));
    assert_decodes!(0x005c0263, I::Beq(..));
    assert_decodes!(0x005c1263, I::Bne(..));
    assert_decodes!(0x005c5263, I::Bge(..));
    assert_decodes!(0x005c7263, I::Bgeu(..));
    assert_decodes!(0x005c4263, I::Blt(..));
    assert_decodes!(0x005c6263, I::Bltu(..));
    assert_decodes!(0x00043283, I::Ld(..));
    assert_decodes!(0x00543023, I::Sd(..));
    assert_decodes!(0x0007879b, I::Addiw(..));
    assert_decodes!(0x0052929b, I::Slliw(..));
    assert_decodes!(0x0052d29b, I::Srliw(..));
    assert_decodes!(0x41f7d79b, I::Sraiw(..));
    assert_decodes!(0x40f007bb, I::Subw(..));
    assert_decodes!(0x00f707bb, I::Addw(..));
    assert_decodes!(0x005292bb, I::Sllw(..));
    assert_decodes!(0x0052d2bb, I::Srlw(..));
    assert_decodes!(0x4052d2bb, I::Sraw(..));
    assert_decodes!(0x0002e283, I::Lwu(..));
    assert_decodes!(0x025282b3, I::Mul(..));
    assert_decodes!(0x025292b3, I::Mulh(..));
    assert_decodes!(0x0252b2b3, I::Mulhu(..));
    assert_decodes!(0x0252a2b3, I::Mulhsu(..));
    assert_decodes!(0x0252c2b3, I::Div(..));
    assert_decodes!(0x0252d2b3, I::Divu(..));
    assert_decodes!(0x0252e2b3, I::Rem(..));
    assert_decodes!(0x0252f2b3, I::Remu(..));
    assert_decodes!(0x035282bb, I::Mulw(..));
    assert_decodes!(0x0352c2bb, I::Divw(..));
    assert_decodes!(0x0352d2bb, I::Divuw(..));
    assert_decodes!(0x0352e2bb, I::Remw(..));
    assert_decodes!(0x0352f2bb, I::Remuw(..));
    assert_decodes!(0x1002a2af, I::Lrw(..));
    assert_decodes!(0x1852a2af, I::Scw(..));
    assert_decodes!(0x0852a2af, I::Amoswapw(..));
    assert_decodes!(0x0052a2af, I::Amoaddw(..));
    assert_decodes!(0x2052a2af, I::Amoxorw(..));
    assert_decodes!(0x4052a2af, I::Amoorw(..));
    assert_decodes!(0x6052a2af, I::Amoandw(..));
    assert_decodes!(0x8052a2af, I::Amominw(..));
    assert_decodes!(0xc052a2af, I::Amominuw(..));
    assert_decodes!(0xa052a2af, I::Amomaxw(..));
    assert_decodes!(0xe052a2af, I::Amomaxuw(..));
    assert_decodes!(0x1002b2af, I::Lrd(..));
    assert_decodes!(0x185032af, I::Scd(..));
    assert_decodes!(0x085332af, I::Amoswapd(..));
    assert_decodes!(0x605332af, I::Amoandd(..));
    assert_decodes!(0x005332af, I::Amoaddd(..));
    assert_decodes!(0x205332af, I::Amoxord(..));
    assert_decodes!(0x405332af, I::Amoord(..));
    assert_decodes!(0x805332af, I::Amomind(..));
    assert_decodes!(0xc05332af, I::Amominud(..));
    assert_decodes!(0xa05332af, I::Amomaxd(..));
    assert_decodes!(0xe05332af, I::Amomaxud(..));
    assert_decodes!(0x1852f343, I::Fmadds(..));
    assert_decodes!(0x1852f347, I::Fmsubs(..));
    assert_decodes!(0x1852f34b, I::Fnmsubs(..));
    assert_decodes!(0x1852f34f, I::Fnmadds(..));
    assert_decodes!(0x0852f353, I::Fsubs(..));
    assert_decodes!(0x0010f053, I::Fadds(..));
    assert_decodes!(0x1052f353, I::Fmuls(..));
    assert_decodes!(0x1852f353, I::Fdivs(..));
    assert_decodes!(0x5802f353, I::Fsqrts(..));
    assert_decodes!(0x205302d3, I::Fsgnjs(..));
    assert_decodes!(0x205312d3, I::Fsgnjns(..));
    assert_decodes!(0x205322d3, I::Fsgnjxs(..));
    assert_decodes!(0x285302d3, I::Fmins(..));
    assert_decodes!(0x285312d3, I::Fmaxs(..));
    assert_decodes!(0xc00372d3, I::Fcvtws(..));
    assert_decodes!(0xc01372d3, I::Fcvtwus(..));
    assert_decodes!(0xf00082d3, I::Fmvwx(..));
    assert_decodes!(0xa07322d3, I::Feqs(..));
    assert_decodes!(0xa07312d3, I::Flts(..));
    assert_decodes!(0xa07302d3, I::Fles(..));
    assert_decodes!(0xe00312d3, I::Fclasss(..));
    assert_decodes!(0xd002f1d3, I::Fcvtsw(..));
    assert_decodes!(0xd012f1d3, I::Fcvtswu(..));
    assert_decodes!(0xe00280d3, I::Fmvxw(..));
    assert_decodes!(0x22628353, I::Fsgnjd(..));
    assert_decodes!(0x4202f353, I::Fcvtds(..));
    assert_decodes!(0x00002287, I::Flw(..));
    assert_decodes!(0x00502027, I::Fsw(..));
    assert_decodes!(0x00003287, I::Fld(..));
    assert_decodes!(0x0052b227, I::Fsd(..));
}

#[test]
fn compressed_opcode_fixtures() {
    assert_decodes!(0x0020, I::Addi(..)); // caddi4spn
    assert_decodes!(0x2008, I::Fld(..)); // cfld
    assert_decodes!(0x4008, I::Lw(..)); // clw
    assert_decodes!(0x6008, I::Ld(..)); // cld
    assert_decodes!(0xa008, I::Fsd(..)); // cfsd
    assert_decodes!(0xc008, I::Sw(..)); // csw
    assert_decodes!(0xe008, I::Sd(..)); // csd
    assert_decodes!(0x0001, I::Addi(..)); // cnop
    assert_decodes!(0x0515, I::Addi(..)); // caddi
    assert_decodes!(0x2515, I::Addiw(..)); // caddiw
    assert_decodes!(0x4515, I::Addi(..)); // cli
    assert_decodes!(0x6141, I::Addi(..)); // caddi16sp
    assert_decodes!(0x6521, I::Lui(..)); // clui
    assert_decodes!(0x8121, I::Srli(..)); // csrli
    assert_decodes!(0x8521, I::Srai(..)); // csrai
    assert_decodes!(0x8921, I::Andi(..)); // candi
    assert_decodes!(0x8d01, I::Sub(..)); // csub
    assert_decodes!(0x8d21, I::Xor(..)); // cxor
    assert_decodes!(0x8d41, I::Or(..)); // cor
    assert_decodes!(0x8d61, I::And(..)); // cand
    assert_decodes!(0x9d01, I::Subw(..)); // csubw
    assert_decodes!(0x9d21, I::Addw(..)); // caddw
    assert_decodes!(0xc801, I::Beq(..)); // cbeqz
    assert_decodes!(0xe801, I::Bne(..)); // cbnez
    assert_decodes!(0x0442, I::Slli(..)); // cslli
    assert_decodes!(0x2442, I::Fld(..)); // cfldsp
    assert_decodes!(0x4442, I::Lw(..)); // clwsp
    assert_decodes!(0x6442, I::Ld(..)); // cldsp
    assert_decodes!(0x8402, I::Jalr(..)); // cjr
    assert_decodes!(0x843a, I::Add(..)); // cmv
    assert_decodes!(0x9002, I::Ebreak); // cebreak
    assert_decodes!(0x9402, I::Jalr(..)); // cjalr
    assert_decodes!(0x942a, I::Add(..)); // cadd
    assert_decodes!(0xa42a, I::Fsd(..)); // cfsdsp
    assert_decodes!(0xc42a, I::Sw(..)); // cswsp
    assert_decodes!(0xe416, I::Sd(..)); // csdsp
}

#[test]
fn unsupported_double_precision_opcode_fixtures() {
    // These encodings were recognized by legacy predicates, but never executed.
    assert_decodes!(0x2252f343, I::IllegalInstruction(0x2252f343)); // fmaddd
    assert_decodes!(0x2252f347, I::IllegalInstruction(0x2252f347)); // fmsubd
    assert_decodes!(0x2252f34b, I::IllegalInstruction(0x2252f34b)); // fnmsubd
    assert_decodes!(0x2252f34f, I::IllegalInstruction(0x2252f34f)); // fnmaddd
    assert_decodes!(0x0252f353, I::IllegalInstruction(0x0252f353)); // faddd
    assert_decodes!(0x0a52f353, I::IllegalInstruction(0x0a52f353)); // fsubd
    assert_decodes!(0x1252f353, I::IllegalInstruction(0x1252f353)); // fmuld
    assert_decodes!(0x1a52f353, I::IllegalInstruction(0x1a52f353)); // fdivd
    assert_decodes!(0x5a02f353, I::IllegalInstruction(0x5a02f353)); // fsqrtd
    assert_decodes!(0x22629353, I::IllegalInstruction(0x22629353)); // fsgnjnd
    assert_decodes!(0x2262a353, I::IllegalInstruction(0x2262a353)); // fsgnjxd
    assert_decodes!(0x2a628353, I::IllegalInstruction(0x2a628353)); // fmind
    assert_decodes!(0x2a629353, I::IllegalInstruction(0x2a629353)); // fmaxd
    assert_decodes!(0x4012f353, I::IllegalInstruction(0x4012f353)); // fcvtsd
    assert_decodes!(0xa2522353, I::IllegalInstruction(0xa2522353)); // feqd
    assert_decodes!(0xa2520353, I::IllegalInstruction(0xa2520353)); // fled
    assert_decodes!(0xa2521353, I::IllegalInstruction(0xa2521353)); // fltd
    assert_decodes!(0xe2021353, I::IllegalInstruction(0xe2021353)); // fclassd
    assert_decodes!(0xc20272d3, I::IllegalInstruction(0xc20272d3)); // fcvtwd
    assert_decodes!(0xc21272d3, I::IllegalInstruction(0xc21272d3)); // fcvtwud
    assert_decodes!(0xd21272d3, I::IllegalInstruction(0xd21272d3)); // fcvtdwu
    assert_decodes!(0xd20272d3, I::IllegalInstruction(0xd20272d3)); // fcvtdw
}
