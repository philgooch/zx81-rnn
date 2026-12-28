/* Lets test/emulator.py read the emulated ZX81's memory and press its keys.
   get_emulator.sh copies this into the source of 81-libretro (GPL-3.0) and builds the two together. */
#include <eo.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <ace.h>
#include <zx81.h>
#include <z80.h>
#include <sound.h>
#include <kbstatus.h>
#include <ide.h>
#include <sp0256.h>
extern int rowcounter;
void PCKeyDown(WORD); void PCKeyUp(WORD); extern uint8_t memory[]; 
uint8_t* retro_x_mem(void){ return memory; }
void retro_x_key(int k,int d){ if(d) PCKeyDown(k); else PCKeyUp(k); }
int retro_x_reg(int n){
    switch(n){case 0:return z80.pc.w;case 1:return z80.sp.w;case 2:return z80.iy.w;case 3:return NMI_generator;case 4:return z80.hl.w;case 5:return z80.halted;case 6:return z80.ix.w;case 7:return z80.i;}
    return -1;
}
