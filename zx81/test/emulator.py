"""A 16K ZX81 to poke at, one 50 Hz frame at a time. Run get_emulator.sh first."""
import ctypes as c, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHARS = [' '] + ['#'] * 10 + list('"£$:?()><=+-*/;,.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')


class _Game(c.Structure):
    _fields_ = [('path', c.c_char_p), ('data', c.c_void_p), ('size', c.c_size_t), ('meta', c.c_char_p)]


class ZX81:
    def __init__(self, program):
        lib = self.lib = c.CDLL(os.path.join(HERE, '81_libretro.so'))
        self.picture = None

        def video(d, w, h, pitch):
            if d:
                self.picture = np.ctypeslib.as_array(c.cast(d, c.POINTER(c.c_uint16)), (h, pitch // 2))[:, :w].copy()
        F = c.CFUNCTYPE
        self.callbacks = [F(c.c_bool, c.c_uint, c.c_void_p)(lambda what, d: what == 10),
                          F(None, c.c_void_p, c.c_uint, c.c_uint, c.c_size_t)(video), F(None)(lambda: None),
                          F(c.c_int16, c.c_uint, c.c_uint, c.c_uint, c.c_uint)(lambda *a: 0),
                          F(c.c_size_t, c.c_void_p, c.c_size_t)(lambda d, n: n)]
        for name, f in zip('environment video_refresh input_poll input_state audio_sample_batch'.split(), self.callbacks):
            getattr(lib, 'retro_set_' + name)(f)
        lib.retro_init()
        lib.retro_x_mem.restype = c.POINTER(c.c_uint8)
        lib.retro_load_game.restype = c.c_bool
        self.program = c.create_string_buffer(program, len(program))
        game = _Game(b'x.p', c.cast(self.program, c.c_void_p), len(program), None)
        assert lib.retro_load_game(c.byref(game))
        self.m = np.ctypeslib.as_array(lib.retro_x_mem(), (65536,))

    def run(self, frames=1):
        for _ in range(frames):
            self.lib.retro_run()

    def press(self, k):
        k = {'\n': 13}.get(k, ord(k))
        for down in (1, 0):
            self.lib.retro_x_key(k, down)
            self.run(4)

    def word(self, a):
        return int(self.m[a]) | int(self.m[a+1]) << 8

    def text(self):
        """The 24 lines on the screen."""
        a, o = self.word(0x400C) + 1, []
        for _ in range(24):
            l = ''
            for _ in range(32):                                # stops early if the screen isn't set up yet
                if self.m[a & 65535] == 0x76:
                    break
                l += CHARS[self.m[a & 65535] & 63]
                a += 1
            a += 1
            o.append(l.rstrip())
        return o

    def save_picture(self, f, size=2):
        from PIL import Image
        a = self.picture.astype(np.uint32)
        rgb = np.stack([(a >> 11 & 31) * 255 // 31, (a >> 5 & 63) * 255 // 63, (a & 31) * 255 // 31], -1).astype(np.uint8)
        im = Image.fromarray(rgb)
        im.resize((im.width * size, im.height * size), 0).save(f)
