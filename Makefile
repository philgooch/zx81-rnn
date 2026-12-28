# make            build the ZX81 program from the trained network
# make train      train a new network from nothing (about 50 minutes); then: make WEIGHTS=$PWD/model/build/trained.npz
# make test       check it, once zx81/test/get_emulator.sh has been run
# make dist       the files for a release
export WEIGHTS

all:
	python3 zx81/build.py
train:
	python3 model/train.py
test: all
	python3 zx81/whole.py
	python3 zx81/test/session.py
dist: all
	rm -rf dist && mkdir -p dist
	cp zx81/build/gothic-four.p model/weights/gothic-four.npz dist/
.PHONY: all train test dist
