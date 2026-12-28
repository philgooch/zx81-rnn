; ------------------------------------------------------------------
; GOTHIC 16K IV - a neural network that describes places, for the ZX81
;
; 21,632 weights. A 60-unit GRU picks one word at a time from a small
; dictionary. The place you type is added to its input at every word.
; Runs in SLOW mode, so no IX, IY, AF' or stack tricks: the ROM's
; display code owns those. Tables and addresses come from build.py.
; ------------------------------------------------------------------
        include "layout.inc"

LASTK   equ 4025h
FRAMES  equ 4034h
DFILE   equ 400Ch
SLOWR   equ 0F2Bh
DECODE  equ 07BDh
KBROW   equ 3                   ; screen row you type on
TXROW   equ 6                   ; first row of the description
MAXTYP  equ 28
MAXTOK  equ 40
MAXSEN  equ 4

        org 4082h
start:  call SLOWR
        ld hl,s_title
        ld b,0
        call prstr
        ld hl,s_where
        ld b,2
        call prstr
        ld hl,s_foot
        ld b,23
        call prstr
        xor a
        ld (nlen),a             ; you are nowhere yet
main:   call typein
        ld a,1
        ld (busy),a
        call act
        xor a
        ld (busy),a
        jr main

; ---- screen ------------------------------------------------------
rowadr: ld hl,(DFILE)           ; B = row -> HL = address of column 0
        inc hl
        ld de,33
        inc b
ra1:    dec b
        ret z
        add hl,de
        jr ra1
prstr:  push hl                 ; HL = text ended by 255, B = row
        call rowadr
        pop de
ps1:    ld a,(de)
        inc de
        inc a
        ret z
        dec a
        ld (hl),a
        inc hl
        jr ps1
clrow:  call rowadr             ; blank row B
        ld b,32
cr1:    ld (hl),0
        inc hl
        djnz cr1
        ret

; ---- typing ------------------------------------------------------
; The typed words stay on the screen and are read back from there.
waitk:  ld hl,(LASTK)           ; wait for the keys to be let go...
        inc l
        jr nz,waitk
wk1:    ld bc,(LASTK)           ; ...and then for a key
        ld a,c
        inc a
        jr z,wk1
        call DECODE
        ld a,(hl)
        ret
typein: ld c,0                  ; C = letters typed so far
ti0:    push bc
        call waitk
        pop bc
        ld b,a
        ld a,c
        or a
        jr nz,ti1
        push bc                 ; first key: clear the old line
        ld b,KBROW
        call clrow
        pop bc
ti1:    push bc
        ld b,KBROW
        call rowadr
        ld (hl),12h             ; ">"
        inc hl
        inc hl
        pop bc
        ld (typed),hl
        ld e,c
        ld d,0
        add hl,de
        ld a,b
        cp 76h
        jr z,tidone
        cp 77h
        jr z,rub
        ld a,c
        cp MAXTYP
        jr z,ti0
        ld a,b
        or a
        jr z,tisp
        cp 26h
        jr c,ti0
        cp 40h
        jr nc,ti0
tiput:  ld (hl),b
        inc hl
        inc c
ticur:  ld (hl),80h             ; cursor
        jr ti0
tisp:   ld a,c                  ; no space at the start or twice running
        or a
        jr z,ti0
        dec hl
        ld a,(hl)
        inc hl
        or a
        jr nz,tiput
        jr ti0
rub:    ld a,c
        or a
        jr z,ti0
        ld (hl),0
        dec hl
        dec c
        jr ticur
tidone: ld (hl),0
        ld de,(FRAMES)          ; stir the random numbers with the clock
        ld hl,(seed)
        add hl,de
        ld a,h
        or l
        jr nz,td1
        inc l
td1:    ld (seed),hl
        ld a,c
        or a
        jr nz,td2
        call pick               ; nothing typed: wander somewhere
        ld de,(typed)
        ld a,(wlen)
        ld c,a
        ld b,0
        ldir
td2:    ld hl,(seed)            ; kept so a run can be repeated
        ld (seed0),hl
        ret

; Pick a place from the list, but not the same one twice running.
; HL = its name, with noughts after it.
pick:   call rnd
        ld a,l
        and 63
        cp NPLACE
        jr nc,pick
        ld hl,lastp
        cp (hl)
        jr z,pick
        ld (hl),a
        ld hl,PLACES
        ld b,0
pk1:    ld c,(hl)
        inc hl
        or a
        jr z,pk2
        add hl,bc
        dec a
        jr pk1
pk2:    ld a,c
        ld (wlen),a
        ld de,wbuf
        ldir
        xor a
        ld (de),a
        inc de
        ld (de),a
        ld hl,wbuf
        ret
isplace: ld de,NOUNS            ; Z if the word with code HL is no place we know
        call lookup
        cp PG+NPG-1
        ret

; HL = a word -> DE = where it starts, B = its length, HL = just after it
word:   ld d,h
        ld e,l
        ld b,0
wo1:    ld a,(hl)
        or a
        ret z
        inc hl
        inc b
        jr wo1

; ---- a place, or something to do? ---------------------------------
; Groups in CMDS: 0 deeds, 1 ways of leaving, 2 directions,
;                 3 small words, 4 words that need no THE. 5 = none of them.
act:    call page
        ld hl,(typed)
        call word
        ld (cur),hl
        ex de,hl
        push hl
        push bc
        call hash
        ld (lasth),hl
        call class
        ld (cls),a
        pop bc
        pop hl
        cp 3
        jp nc,acpl
        cp 2
        jr nz,ac1
        push hl                 ; NORTH is a direction, NORTH TOWER a place
        ld hl,(cur)
        inc hl
        ld a,(hl)
        pop hl
        or a
        jp nz,acpl
ac1:    push hl
        push bc
        ld hl,s_you
        ld b,3
        call prword
        ld a,(cls)
        cp 2
        ld hl,s_go
        ld b,2
        call z,prword
        pop bc
        pop hl
        call say
        ld a,1
ac2:    ld (need),a             ; 1 = the next word may want THE before it
        ld hl,(cur)
        inc hl
        ld a,(hl)
        or a
        jr z,ac5
        call word
        ld (cur),hl
        ex de,hl
        push hl
        push bc
        call hash
        ld (lasth),hl
        call class
        cp 4
        jr z,ac3
        and 0FEh
        cp 2
        ld a,1
        jr z,ac4
        ld a,(need)
        or a
        ld hl,s_the
        ld b,3
        call nz,prword
ac3:    xor a
ac4:    pop bc
        pop hl
        push af
        call say
        pop af
        jr ac2
ac5:    ld a,1Bh                ; "."
        call putc
        ld a,(cls)
        or a
        jr nz,ac6
        ld a,(nlen)             ; a deed: you stay where you are
        or a
        jr nz,detail
ac6:    ld hl,(lasth)           ; leaving, for somewhere it knows?
        call isplace
        jr z,ac7
        call typedpl
        jr detail
ac7:    call pick               ; no: end up anywhere
        call setpl
        ld a,(cls)
        or a
        jr z,detail
        jr opening
acpl:   call typedpl
        jr opening

class:  ld de,CMDS
        jp lookup
say:    ld a,b                  ; print a word; N, S, E, W, U, D in full
        dec a
        jr nz,say2
        push hl
        call hash
        call class
        pop hl
        ld b,1
        cp 2
        jr nz,say2
        ld c,(hl)
        ld hl,DIRS
say1:   ld b,(hl)
        inc hl
        ld a,(hl)
        cp c
        jr z,say2
        ld e,b
        ld d,0
        add hl,de
        jr say1
say2:   jp prword

; Carry on from here without saying where: think "YOU FIND A place." first.
detail: call begin
        ld (tok),hl
        call cursor
        ld hl,FORCE
de1:    ld e,(hl)
        inc hl
        push hl
        ld d,0
        push de
        call think
        pop hl
        ld (tok),hl
        ld a,l
        pop hl
        dec a
        jr nz,de1
        ld hl,1
        jr ds2
opening: call begin
ds2:    ld (tok),hl
        call cursor
        call think              ; HL = next word
        ld (tok),hl
        ld de,(logp)
        ld a,l
        ld (de),a
        inc de
        ld a,h
        ld (de),a
        inc de
        ld (logp),de
        call uncurs
        ld a,h
        or l
        ret z                   ; the end
        call emit
        ld hl,(tok)
        ld de,-1                ; "." ends a sentence
        add hl,de
        ld a,h
        or l
        jr nz,ds3
        ld hl,nsen
        inc (hl)
        call endsen
        ld a,(nsen)
        cp MAXSEN
        ret z
ds3:    ld hl,ntok
        inc (hl)
        ld a,(hl)
        cp MAXTOK
        ret z
        ld hl,(tok)
        jr ds2

page:   ld b,TXROW              ; wipe the last description
ds0:    push bc
        call clrow
        pop bc
        inc b
        ld a,b
        cp 23
        jr nz,ds0
        ld b,TXROW
        call rowadr
        ld (pp),hl
        xor a
        ld (col),a
        ret
begin:  xor a
        ld (penda),a
        ld (ntok),a
        ld (nsen),a
        ld hl,hv
        ld b,60
ds1:    ld (hl),a
        inc hl
        djnz ds1
        ld hl,logb
        ld (logp),hl
        dec hl
        ld (hl),h               ; nothing before the first word
        call newsen
        ld hl,BAR
        ret

; ---- which group of places is it? --------------------------------
hash:   ld de,0                 ; HL = letters, B = how many -> HL = code
ha1:    push hl
        ld h,d
        ld l,e
        add hl,hl               ; times 9, plus the letter
        add hl,hl
        add hl,hl
        add hl,de
        ex de,hl
        pop hl
        ld a,(hl)
        inc hl
        add a,e
        ld e,a
        jr nc,ha2
        inc d
ha2:    djnz ha1
        ex de,hl
        ret
; DE = table: first token, groups, then per group a count and its codes.
; Returns A = token - 256. Not found gives the token after the last group.
lookup: ld a,(de)
        ld c,a
        inc de
        ld a,(de)
        ld b,a
        inc de
lk1:    ld a,(de)
        inc de
        or a
        jr z,lk4
        push bc
        ld b,a
lk2:    ld a,(de)
        inc de
        cp l
        ld a,(de)
        inc de
        jr nz,lk3
        cp h
        jr nz,lk3
        pop bc
        ld a,c
        ret
lk3:    djnz lk2
        pop bc
lk4:    inc c
        djnz lk1
        ld a,c
        ret

typedpl: ld hl,(typed)
; This is where you are now: HL = the words, ended by two noughts.
setpl:  ld de,plbuf
        ld bc,30
        ldir
        ld hl,plbuf
        xor a
        ld (nlen),a
sp1:    ld a,(hl)               ; the last word and the one before
        or a
        jr z,parse
        ld de,(noun)
        ld (adj),de
        ld a,(nlen)
        ld (alen),a
        ld (noun),hl
        call word
        ld a,b
        ld (nlen),a
        inc hl
        jr sp1
parse:  ld hl,cond              ; cond = place + adjective
        ld b,16
        xor a
pa1:    ld (hl),a
        inc hl
        djnz pa1
        ld hl,(noun)
        ld a,(nlen)
        ld b,a
        call hash
        ld de,NOUNS
        call lookup
        call addcond
        ld a,(alen)
        or a
        ret z
        ld b,a
        ld hl,(adj)
        call hash
        call class              ; THE, UNDER, OPEN... describe nothing
        cp 5
        jr z,pa2
        cp 2
        jr z,pa2
        xor a
        ld (alen),a
        ret
pa2:    ld a,(alen)
        ld b,a
        ld hl,(adj)
        call hash
        ld de,ADJS
        call lookup
addcond: ld l,a
        ld h,1
        ld de,cond
        ; fall through: add word HL's numbers to the 16 at DE
addemb: ld bc,EM
        add hl,bc
        ld b,8
ae1:    ld a,(hl)
        push hl
        call ae2
        rrca
        rrca
        rrca
        rrca
        call ae2
        pop hl
        push de
        ld de,NROW
        add hl,de
        pop de
        djnz ae1
        ret
ae2:    ld c,a                  ; low nibble n -> 2n-15, added to (DE)
        and 15
        add a,a
        sub 15
        ld l,a
        ld a,(de)
        add a,l
        ld (de),a
        inc de
        ld a,c
        ret

cursor: ld a,80h
        jr cu1
uncurs: xor a
cu1:    ld de,(pp)
        ld c,a
        ld a,(de)
        cp 76h
        ret z
        ld a,c
        ld (de),a
        ret

; Has this sentence already been said? If so, take it back.
newsen: ld hl,(pp)
        ld (spp),hl
        ld a,(col)
        ld (scol),a
        ld hl,(logp)
        ld (slog),hl
        ret
endsen: ld hl,logb
es1:    ld (cmpp),hl            ; HL = start of an earlier sentence
        ld de,(slog)
        or a
        sbc hl,de
        jr z,newsen             ; none left: keep it
        add hl,de
es2:    ld a,(de)
        cp (hl)
        jr nz,es3
        inc de
        inc hl
        ld a,(de)
        cp (hl)
        jr nz,es3
        inc de
        inc hl
        push hl
        ld hl,(logp)
        or a
        sbc hl,de
        pop hl
        jr nz,es2
        ld hl,nsen              ; the same: rub it out
        dec (hl)
        ld hl,(slog)
        ld (logp),hl
        ld hl,(spp)
        ld de,(pp)
es4:    ld a,(hl)
        cp 76h
        jr z,es5
        ld (hl),0
es5:    inc hl
        ld a,l
        cp e
        jr nz,es4
        ld a,h
        cp d
        jr nz,es4
        ld hl,(spp)
        ld (pp),hl
        ld a,(scol)
        ld (col),a
        ret
es3:    ld hl,(cmpp)            ; on to the sentence after that
es6:    ld a,(hl)
        inc hl
        dec a
        or (hl)
        inc hl
        jr nz,es6
        jr es1

; ---- print one word ----------------------------------------------
emit:   ld hl,(tok)
        ld a,h
        or a
        jp nz,emw
        ld a,l
        cp 6                    ; hold "A" back until the next word is known
        jr z,ema
        jp nc,emw
        cp 3
        jr z,emn
        cp 4
        jr z,emj
        ld c,1Bh                ; "."
        dec a
        jr z,emp
        ld c,1Ah                ; ","
        dec a
        jr z,emp
        ld de,-6                ; "S" on the end of a word
        call plural             ; but THE RUINS LIE
        ret z
        ld c,38h
emp:    push bc
        ld hl,s_a
        ld b,1
        ld a,(penda)
        or a
        call nz,prword
        xor a
        ld (penda),a
        pop bc
        ld a,c
putc:   ld hl,(pp)
        ld (hl),a
        inc hl
        ld (pp),hl
        ld hl,col
        inc (hl)
        ret
ema:    ld (penda),a
        ret
emn:    ld hl,(noun)
        ld a,(nlen)
        jr em1
emj:    ld hl,(adj)
        ld a,(alen)
em1:    ld b,a
        ld a,(penda)
        or a
        jp z,prword
        push hl
        push bc
        call nounS              ; A CELLAR but THE RUINS
        jr nz,em4
        ld hl,s_the
        ld b,3
        jr em5
nounS:  ld hl,(noun)            ; Z if the place ends in S; HL = that letter
        ld a,(nlen)
        ld c,a
        ld b,0
        add hl,bc
        dec hl
        ld a,(hl)
        cp 38h
        ret
plural: ld hl,(logp)            ; Z if the word DE bytes back was the place,
        add hl,de               ; and it ends in S but not SS
        ld a,(hl)
        cp 3
        ret nz
        inc hl
        ld a,(hl)
        or a
        ret nz
        call nounS
        ret nz
        dec hl
        cp (hl)
        jr z,pl1
        xor a
        ret
pl1:    inc a
        ret
emw:    call decode
        ld de,-4
        call plural
        jr nz,em7
        ld hl,wbuf-1            ; after THE RUINS a verb loses its S
        ld a,(wlen)
        ld e,a
        ld d,0
        add hl,de
        ld a,(hl)
        cp 38h
        jr nz,em7
        ld a,e
        dec a
        ld (wlen),a
        ld hl,s_are             ; IS turns into ARE
        ld b,3
        cp 2
        jp c,prword
        ld hl,s_have            ; HAS into HAVE
        ld b,4
        jp z,prword
em7:    ld hl,wbuf
        ld a,(wlen)
        ld b,a
        ld a,(penda)
        or a
        jr z,prword
        push hl
        push bc
em4:    pop bc
        pop hl
        push hl
        push bc
        ld a,(hl)
        ld hl,vowels
        ld bc,5
        cpir
        ld hl,s_a
        ld b,1
        jr nz,em5
        inc b                   ; AN before a vowel
em5:    call prword
        xor a
        ld (penda),a
        pop bc
        pop hl
prword: ld a,(col)              ; HL = letters, B = how many
        or a
        jr z,pw2
        add a,b
        cp 30                   ; leave room for "S."
        jr c,pw1
        push hl
        ld hl,(pp)
        ld a,(col)
        ld e,a
        ld a,33
        sub e
        ld e,a
        ld d,0
        add hl,de
        ld (pp),hl
        xor a
        ld (col),a
        pop hl
        jr pw2
pw1:    push hl
        xor a
        call putc
        pop hl
pw2:    ld a,(hl)
        inc hl
        push hl
        call putc
        pop hl
        djnz pw2
        ret

; ---- find word HL in the dictionary ------------------------------
; Words are sorted by length, 5 bits a letter, with no gaps.
decode: ld de,-6
        add hl,de
        ld de,LENS
        exx
        ld hl,0                 ; HL' = letters skipped
        exx
        ld b,0
dc1:    inc b                   ; B = length
        ld a,(de)
        inc de
        ld c,a
        ld a,l
        sub c
        ld l,a
        jr nc,dc2
        dec h
        bit 7,h
        jr nz,dc3
dc2:    ld a,c
        call skipl
        jr dc1
dc3:    ld a,l
        add a,c
        call skipl
        ld a,b
        ld (wlen),a
        exx
        ld d,h                  ; times 5 bits
        ld e,l
        add hl,hl
        add hl,hl
        add hl,de
        ld a,l
        and 7
        ld b,3
dc4:    srl h
        rr l
        djnz dc4
        ld de,DICT
        add hl,de
        ld c,80h                ; C = mask of the next bit
        or a
        jr z,dc6
        ld b,a
dc5:    rrc c
        djnz dc5
dc6:    exx
        ld hl,wbuf
dc7:    exx
        ld de,500h              ; 5 bits into E
dc8:    ld a,(hl)
        and c
        add a,255
        rl e
        rrc c
        jr nc,dc9
        inc hl
dc9:    dec d
        jr nz,dc8
        ld a,e
        exx
        add a,26h
        ld (hl),a
        inc hl
        djnz dc7
        ret
skipl:  push bc                 ; HL' = HL' + A * B
        exx
        pop bc
        ld e,a
        ld d,0
sk1:    add hl,de
        djnz sk1
        exx
        ret

; ==================================================================
; The network
; ==================================================================
think:  ld hl,cond              ; input = this word + the place
        ld de,ev
        ld bc,16
        ldir
        ld hl,(tok)
        ld de,ev
        call addemb

        ld hl,AU                ; AU = U x memory
        ld (acc),hl
        ld a,3                  ; keep the top byte of (total / 16)
        ld (shft),a
        ld a,4
        ld (nper),a
        xor a
        ld (tlim),a
        ld a,60
        ld (nin),a
        ld b,45                 ; rows / 4
        ld de,WU
        ld hl,hv
        call matrix
        ld hl,AW                ; AW = W x input
        ld (acc),hl
        ld a,1
        ld (shft),a
        ld a,16
        ld (nin),a
        ld b,45
        ld de,WW
        ld hl,ev
        call matrix
        ld hl,AW                ; that one is wanted 4 times bigger
        ld b,180
th0:    sla (hl)
        inc hl
        rl (hl)
        dec hl
        sla (hl)
        inc hl
        rl (hl)
        inc hl
        djnz th0

        ld hl,AU                ; bring each block to units of 1/32
        ld de,SCALES
        ld b,6
th1:    push bc
        ld a,(de)
        inc de
        push de
        ld (mm),a
        ld b,60
        call scale
        pop de
        pop bc
        djnz th1
        ld hl,AW                ; and add the biases
        ld de,BIAS
        ld b,180
th2:    ld a,(de)
        inc de
        push de
        ld e,a
        rla
        sbc a,a
        ld d,a
        sla e
        rl d
        ld a,(hl)
        add a,e
        ld (hl),a
        inc hl
        ld a,(hl)
        adc a,d
        ld (hl),a
        inc hl
        pop de
        djnz th2

        ld hl,AU                ; update the memory, one unit at a time
        ld (pu),hl
        ld hl,hv
        ld (ph),hl
        ld b,60
th3:    push bc
        ld hl,(pu)
        call gate
        ld (zz),a               ; how much to change
        ld hl,(pu)
        ld de,120
        add hl,de
        call gate               ; how much of the old memory to use
        ld hl,(pu)
        ld de,240
        add hl,de
        ld e,(hl)
        inc hl
        ld d,(hl)
        ld bc,359
        add hl,bc
        push hl
        ex de,hl
        call mul
        ex de,hl
        pop hl
        ld a,(hl)
        inc hl
        ld h,(hl)
        ld l,a
        add hl,de
        call sat
        ld de,TANHT
        add hl,de
        ld a,(hl)
        ld e,a                  ; DE = proposed value
        rla
        sbc a,a
        ld d,a
        ld hl,(ph)
        ld a,(hl)
        ld l,a
        rla
        sbc a,a
        ld h,a
        ex de,hl
        or a
        sbc hl,de
        ld a,(zz)
        call mul
        ld a,l
        ld hl,(ph)
        add a,(hl)
        ld (hl),a
        inc hl
        ld (ph),hl
        ld hl,(pu)
        inc hl
        inc hl
        ld (pu),hl
        pop bc
        djnz th3

        call unpackP            ; it borrows the space AU and AW have finished with
        ld hl,AU                ; squeeze 60 numbers into 16
        ld (acc),hl
        ld a,3
        ld (shft),a
        ld a,1
        ld (nper),a
        ld (tlim),a
        ld a,60
        ld (nin),a
        ld b,4
        ld de,PX
        ld hl,hv
        call matrix
        ld hl,AU
        ld de,vv
        ld b,16
th4:    push bc
        push de
        ld e,(hl)
        inc hl
        ld d,(hl)
        inc hl
        push hl
        ex de,hl
        ld a,MP
        call mul
        ld de,4
        add hl,de
        ld b,3
th5:    sra h
        rr l
        djnz th5
        call sat
        xor 80h
        pop hl
        pop de
        ld (de),a
        inc de
        pop bc
        djnz th4

        ld hl,SC                ; a score for every word
        ld (acc),hl
        ld a,4
        ld (shft),a
        ld a,2
        ld (nper),a
        xor a
        ld (tlim),a
        ld a,16
        ld (nin),a
        ld b,(NOUT+1)/4
        ld de,EM
        ld hl,vv
        call matrix

; Pick a word. Those within reach of the best score share the odds.
; Starting a sentence it may be adventurous; part-way through, careful.
choose: ld c,NEXPS
        ld hl,(tok)
        dec hl
        ld a,h
        or l
        jr z,ch0                ; just had a full stop
        ld de,BAR-1
        sbc hl,de
        jr z,ch0                ; or nothing yet
        ld c,NEXP
ch0:    ld a,c
        ld (lim1+1),a
        ld (lim2+1),a
        ld a,(alen)             ; no adjective typed: never choose "#"
        or a
        jr nz,ch1
        ld a,0C0h
        ld (SC+9),a
ch1:    ld hl,SC                ; add each word's own bias, find the best
        ld de,OBIAS
        ld bc,8000h             ; C,B = best so far, low and high
        ld a,NOUT/2
        call ch2
        ld a,NOUT-NOUT/2
        call ch2
        ld (best),bc
        ld hl,SC                ; list the contenders and add up the odds
        ld de,0
        ld (total),de
        exx
        ld hl,cand
        exx
        ld b,NOUT/2
        call wa1
        ld b,NOUT-NOUT/2
        call wa1
        call rnd
        ld de,(total)
        or a
ch6:    sbc hl,de
        jr nc,ch6
        add hl,de
        ld de,cand
ch7:    ld a,(de)               ; walk down the list to the winner
        inc de
        ld c,a
        ld b,0
        or a
        sbc hl,bc
        jr c,ch8
        inc de
        inc de
        jr ch7
ch8:    ex de,hl
        ld e,(hl)
        inc hl
        ld d,(hl)
        ex de,hl
        ret

ch2:    ld (chn),a              ; A scores at HL, biases at DE
ch3:    ld a,(de)               ; two 4-bit codes a byte
        bit 1,l
        jr z,ch3a
        rrca
        rrca
        rrca
        rrca
        inc de
ch3a:   and 15
        push de
        add a,OBT&255
        ld e,a
        ld a,0
        adc a,OBT/256
        ld d,a
        ld a,(de)
        ld e,a
        rla
        sbc a,a
        ld d,a
        ld a,(hl)
        add a,e
        ld (hl),a
        ld e,a
        inc hl
        ld a,(hl)
        adc a,d
        ld (hl),a
        inc hl
        ld d,a
        ld a,c                  ; best - this
        sub e
        ld a,b
        sbc a,d
        jp pe,ch5
        jp p,ch4
ch9:    ld b,d
        ld c,e
ch4:    pop de
        ld a,(chn)
        dec a
        ld (chn),a
        jr nz,ch3
        ret
ch5:    jp p,ch9
        jr ch4

wa1:    ld a,(best)             ; B scores at HL, DE = word number
        sub (hl)
        inc hl
        jr c,wa2
lim1:   cp NEXP
        jr nc,wa3
        ld c,a
        ld a,(best+1)
        cp (hl)
        jr nz,wa3
wa4:    push hl
        push de
        ld e,c
        ld d,0
        ld hl,EXPT
        add hl,de
        ld a,(hl)
        ld e,a
        ld hl,(total)
        add hl,de
        ld (total),hl
        pop de
        pop hl
        push de
        exx
        pop de
        ld (hl),a
        inc hl
        ld (hl),e
        inc hl
        ld (hl),d
        inc hl
        exx
wa3:    inc hl
        inc de
        djnz wa1
        ret
wa2:
lim2:   cp NEXP                 ; the low byte borrowed: the high bytes differ by 1
        jr nc,wa3
        ld c,a
        ld a,(best+1)
        dec a
        cp (hl)
        jr nz,wa3
        jr wa4

; ---- matrix x vector ---------------------------------------------
; HL = inputs (signed bytes), DE = packed weights, B = rows / 4.
; A weight byte holds four 2-bit weights or two 4-bit ones, so the inputs
; it meets can only add up to 256 different totals. Work those out once,
; keep the top byte of each, and every weight byte becomes one lookup.
; Weights are odd (2n-3 or 2n-15). A 4-bit weight is treated as two
; 2-bit ones, the second worth four times as much.
matrix: ld (minp),hl
        ld (mwt),de
        ld a,b
        ld (mrow),a
        ld a,(nper)             ; tables = inputs / inputs per table
        ld c,a
        ld a,(nin)
        ld d,0
mx1:    inc d
        sub c
        jr nz,mx1
        ld a,d
        ld (ntab),a
        ld hl,0                 ; every table entry is 128 too big
        ld e,l                  ; so start each row at -128 x tables
        srl d
        rr e
        or a
        sbc hl,de
        ex de,hl
        ld hl,(acc)
        ld a,(mrow)
        add a,a
        ld b,a
mx2:    ld (hl),e
        inc hl
        ld (hl),d
        inc hl
        ld (hl),e
        inc hl
        ld (hl),d
        inc hl
        djnz mx2

mxg:    ld hl,0                 ; DD = the four step sizes, BC = their sum
        ld (dd+4),hl
        ld (dd+6),hl
        ld b,h
        ld c,l
        ld de,dd
        ld a,(nper)
mx3:    ld (mcnt),a
        ld hl,(minp)
        ld a,(hl)
        inc hl
        ld (minp),hl
        ld h,a                  ; step = input x 512 / 2^s
        ld l,0
        ld a,(shft)
mx4:    sra h
        rr l
        dec a
        jr nz,mx4
        call mx9
        ld a,(nper)
        cp 4
        jr z,mx5
        add hl,hl
        add hl,hl
        call mx9
mx5:    ld a,(mcnt)
        dec a
        jr nz,mx3
        ld h,b                  ; first total = 128.5 - 1.5 x sum
        ld l,c
        sra h
        rr l
        or a
        sbc hl,bc
        or a                    ; ties are common, so this carry matters
        sbc hl,bc
        ld bc,8080h
        add hl,bc
        push hl
        ld hl,(dd)
        ld (mb1+1),hl
        ld (mb2+1),hl
        ld (mb3+1),hl
        ld (mb4+1),hl
        ld d,h
        ld e,l
        add hl,hl
        add hl,hl
        ex de,hl
        ld hl,(dd+2)
        or a
        sbc hl,de
        ld (mk1+1),hl
        ld (mk2+1),hl
        ld (mk3+1),hl
        pop hl
        ld de,TAB
        ld a,4
        ld (mc3),a
mx6:    push hl
        ld a,4
mx7:    ld (mc2),a
        push hl
mb1:    ld bc,0
        rept 4
        ld a,h
        ld (de),a
        inc e
        add hl,bc
        endr
mk1:    ld bc,0
        add hl,bc
mb2:    ld bc,0
        rept 4
        ld a,h
        ld (de),a
        inc e
        add hl,bc
        endr
mk2:    ld bc,0
        add hl,bc
mb3:    ld bc,0
        rept 4
        ld a,h
        ld (de),a
        inc e
        add hl,bc
        endr
mk3:    ld bc,0
        add hl,bc
mb4:    ld bc,0
        rept 4
        ld a,h
        ld (de),a
        inc e
        add hl,bc
        endr
        pop hl
        ld a,(tlim)
        or a
        jr nz,mx8
        ld bc,(dd+4)
        add hl,bc
        ld a,(mc2)
        dec a
        jr nz,mx7
        pop hl
        ld bc,(dd+6)
        add hl,bc
        ld a,(mc3)
        dec a
        ld (mc3),a
        jr nz,mx6
        jr mxa
mx8:    pop hl

mxa:    ld a,(mrow)             ; one lookup for each row
        exx
        ld b,a
        exx
        ld hl,(mwt)
        ld de,(acc)
        ld b,TAB/256
mxr:
        rept 4
        ld c,(hl)
        inc hl
        ld a,(bc)
        ex de,hl
        add a,(hl)
        ld (hl),a
        inc l
        jr nc,$+3
        inc (hl)
        inc hl
        ex de,hl
        endr
        exx
        dec b
        exx
        jp nz,mxr
        ld a,(nper)             ; the word table has extra rows to step over
        cp 2
        jr nz,mxb
        ld de,NROW-NOUT-1
        add hl,de
mxb:    ld (mwt),hl
        ld hl,ntab
        dec (hl)
        jp nz,mxg
        ret
mx9:    ex de,hl                ; store a step and add it to the sum
        ld (hl),e
        inc hl
        ld (hl),d
        inc hl
        ex de,hl
        push hl
        add hl,bc
        ld b,h
        ld c,l
        pop hl
        ret
; HL = (HL x A + 128) / 256, HL signed, A 0-255
mul:    ld d,h
        ld e,l
        ld hl,128
        rept 8
        rra
        jr nc,$+3
        add hl,de
        sra h
        rr l
        endr
        ret

scale:  push bc                 ; B numbers at HL, times (mm)
        ld e,(hl)
        inc hl
        ld d,(hl)
        push hl
        ex de,hl
        ld a,(mm)
        call mul
        ex de,hl
        pop hl
        ld (hl),d
        dec hl
        ld (hl),e
        inc hl
        inc hl
        pop bc
        djnz scale
        ret

gate:   ld e,(hl)               ; (AU + AW) -> 0-255 through the sigmoid
        inc hl
        ld d,(hl)
        ld bc,359
        add hl,bc
        ld a,(hl)
        inc hl
        ld h,(hl)
        ld l,a
        add hl,de
        sra h
        rr l
        call sat
        ld de,SIGT
        add hl,de
        ld a,(hl)
        ret
sat:    ld a,l                  ; HL limited to -128..127, plus 128, in A and HL
        rla
        sbc a,a
        cp h
        ld a,l
        jr z,sa1
        ld a,h
        cpl
        rla
        sbc a,a                 ; FF if positive, 0 if negative
        xor 80h
sa1:    xor 80h
        ld l,a
        ld h,0
        ret

rnd:    ld hl,(seed)            ; 16-bit xorshift
        ld a,h
        rra
        ld a,l
        rra
        xor h
        ld h,a
        ld a,l
        rra
        ld a,h
        rra
        xor l
        ld l,a
        xor h
        ld h,a
        ld (seed),hl
        ret

unpackP: ld hl,WP                ; two weights a byte -> one a byte
        ld de,PX
        ld bc,480
up1:    ld a,(hl)
        and 15
        ld (de),a
        inc de
        ld a,(hl)
        rrca
        rrca
        rrca
        rrca
        and 15
        ld (de),a
        inc de
        inc hl
        dec bc
        ld a,b
        or c
        jr nz,up1
        ret

seed:   defw 1981
codeend:
        include "data.inc"
