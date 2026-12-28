# zx81-rnn

A recurrent neural network that runs on a 16K ZX81 and writes gothic text-adventure rooms, with
everything needed to train it and build the ZX81 program.

![The ZX81 program describing a haunted library, an opened chest and what lies to the north](docs/gothic-four.gif)

*Recorded from an emulator, at four times real speed.*

The program is called **Gothic Four**. Type a place, an action or a direction and it describes what you
find, at about 1.6 seconds a word.

## Just want to run it?

Download `gothic-four.p` from the **Releases** page. Open it in an emulator, or load it with an SD-card
interface such as a ZXpand. It needs a ZX81 with 16K of memory, and starts by itself. Try `CRYPT`, then
`OPEN CHEST`, then `GO NORTH`. NEWLINE on its own takes you somewhere at random.

It has been tested in emulators (EightyOne's hardware model, ZEsarUX, and an iPhone emulator), but not
yet on a real machine. If you try it on one, please open an issue and say how it went.

## The network

It's a [GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit), a type of [recurrent neural network](https://en.wikipedia.org/wiki/Recurrent_neural_network), with 60 units and 21,632 weights. It picks one whole word at a
time from a list of 385, or a mark such as a full stop.

- **Size:** 2 bits for each recurrent weight and 4 bits for each number in the word table, about 7.4K
  in all. The dictionary, tables and program take the rest.
- **Place:** each kind of place and adjective has its own 16 numbers, which are added to the input at
  every word. That's how a moor stays a moor. A word it doesn't know counts as "somewhere".
- **Arithmetic:** whole numbers only. The Z80 works out every possible sum of four weights once, then
  looks them up, so each byte of weights costs one table read.
- **Checked word for word:** given the same random numbers, the ZX81 program and its Python copy write
  the same words, and the tests check it.

### Training data

Most of the training data comes from sentence patterns, such as `SOMEONE HAS LEFT {o} {l}`, filled in
with whatever belongs in each of 31 kinds of place. About 100 more lines are adapted from Lovecraft, Poe,
Stoker, Hodgson, Le Fanu and others now out of copyright.

The patterns can make about 91,000 sentences. The network was shown 7,441 of them. Of the detail lines it
writes:

| | |
|---|---|
| Recited from the lines it was shown | 39% |
| Never shown, but among the 83,662 held back | 53% |
| Neither, and sometimes nonsense | 8% |

A perfect imitator of the patterns would hit a line it had been shown about 47% of the time by chance,
so 39% isn't a sign of memorising. The last row has some of the best lines in it, such as
`NOTHING SPEAKS HERE BUT THE FLOOR`, and some of the worst, such as `IT IS TOO COLD TO BONES`.

## Building the program

You need:

- Python 3.10 or later, with `pip install -r requirements.txt`
- The [sjasmplus](https://github.com/z00m128/sjasmplus) assembler

```sh
make            # the ZX81 program, zx81/build/gothic-four.p
make test       # every check; run zx81/test/get_emulator.sh once first
```

This uses the trained network in `model/weights/gothic-four.npz` and produces exactly the `gothic-four.p` in
the release.

To see what the network writes without building anything:

```sh
python3 model/sample.py
python3 zx81/speak.py "DARK CELLAR" "OPEN CHEST" "GO NORTH"
```

## Training your own model

```sh
make train                                          # about 50 minutes on two CPU cores, no GPU
make WEIGHTS=$PWD/model/build/trained.npz           # build the ZX81 program with the result
```

| Stage | What happens |
|---|---|
| Teacher | A network six times bigger, with full-precision weights, learns the text |
| Student | A 60-unit network learns from the teacher |
| Squash | The student is retrained with 2-bit and 4-bit weights |
| Practice | It writes 120,000 rooms, and the good ones that contain something new become its next lesson. Seven rounds |

You won't get exactly the released network. That one took a longer route, starting from earlier versions
of itself. A full run of this script gave one that sticks closer to its patterns:

| | Released v1.0 | Trained from scratch |
|---|---|---|
| Recited | 39% | 47% |
| Never shown, but sensible | 53% | 50% |
| Off script | 8% | 3% |

The ZX81 program built from it passed every test. It garbles less and surprises you less.
`make train` prints these figures for yours after each round of practice.

To change what it talks about, edit the plain-text files in `model/data/` and delete `model/build/`.
`places.txt` and `things.txt` say what belongs where, `sentences.txt` holds the patterns, and `words.txt`
is everything it can say. Keep `words.txt` to 390 entries at most, and an even number of them. Any
sentence that uses a word outside it is dropped.

## Files

```
model/corpus.py       makes the training text from model/data/
model/network.py      the network, its squashed weights and the training step
model/train.py        the four stages
model/judge.py        sorts what it writes into recited, invented and off script
model/sample.py       prints some rooms
zx81/gothic.asm       the whole ZX81 program in Z80
zx81/commands.py      the verbs and directions it knows, and where wandering can take you
zx81/whole.py         the network in whole numbers
zx81/build.py         packs the weights and tables, assembles, writes the .p file
zx81/speak.py         a Python copy of the ZX81 program
zx81/test/            plays the real program in an emulator and checks every word
```

## Credits and rights

- **Code and training text:** Full disclosure: Claude Code did the heavy lifting on the Python, the Z80
  assembly and the sentence patterns. The idea and the direction were mine.
- **Borrowed lines:** `model/data/borrowed.txt` names the author of each. All of them died more than 70
  years ago. The lines are cut down and reworded to fit 390 words, so don't quote them as the originals.
- **Not included:** the ZX81 ROM and any emulator. `get_emulator.sh` downloads
  [81-libretro](https://github.com/libretro/81-libretro), which has its own licence (GPL-3.0).
- **Licence:** MIT (see `LICENSE`).
