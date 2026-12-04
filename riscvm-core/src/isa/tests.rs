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
