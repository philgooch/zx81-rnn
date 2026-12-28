"""Wrap machine code as a ZX81 .P file: line 1 a REM holding the code at 16514, line 2 RAND USR 16514, set to run by itself."""
import struct


def pfile(code):
    line = lambda n, b: struct.pack('>H', n) + struct.pack('<H', len(b) + 1) + b + b'\x76'
    usr = b'\xf9\xd4' + bytes(28 + int(c) for c in '16514') + b'\x7e' + bytes([0x8f, 0x01, 0x04, 0, 0])
    one, two = line(1, b'\xea' + code), line(2, usr)
    prog = 0x407D
    run = prog + len(one)
    screen_at = run + len(two)
    screen = b'\x76' + (b'\0' * 32 + b'\x76') * 24
    variables = screen_at + len(screen)
    end = variables + 1
    v = bytearray(prog - 0x4009)                               # the system variables

    def put(a, x):
        v[a - 0x4009:a - 0x4009 + 2] = struct.pack('<H', x)
    for a, x in ((0x400A, 2), (0x400C, screen_at), (0x400E, screen_at + 1), (0x4010, variables), (0x4014, end), (0x4016, end + 4),
                 (0x401A, end + 5), (0x401C, end + 5), (0x401F, 0x405D), (0x4023, 2), (0x4025, 0xFFFF), (0x4029, run),
                 (0x4030, 0x0C8D), (0x4034, 0xF5A3), (0x4039, 0x1821)):
        put(a, x)
    for a, x in ((0x4022, 2), (0x4027, 0x0F), (0x4028, 55), (0x4038, 0xBC), (0x403B, 0x40), (0x405C, 0x76)):
        v[a - 0x4009] = x
    assert prog + 5 == 0x4082
    return bytes(v) + one + two + screen + b'\x80'
