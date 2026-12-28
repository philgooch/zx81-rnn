#!/bin/sh
# Fetch and build a 16K ZX81 emulator (81-libretro, which uses EightyOne's hardware model) for test/session.py.
set -e
cd "$(dirname "$0")"
[ -d 81-libretro ] || git clone https://github.com/libretro/81-libretro
cd 81-libretro
git checkout -q 23d3c04f6b0ad608a70a6a958aa2164952a35444
cp ../bridge.c src/bridge.c
grep -q bridge.c build/Makefile.common || echo 'SOURCES_C += src/bridge.c' >> build/Makefile.common
make -f Makefile.libretro
cp 81_libretro.so ..
echo "Ready. Now run:  make test"
