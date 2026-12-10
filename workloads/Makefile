SNIPER ?= $(HOME)/sniper
OUT    ?= ../build

$(OUT)/work: work.c
	@mkdir -p $(OUT)
	$(CC) -O2 -static -Wall -Wextra -DUSE_SIM -I$(SNIPER)/include $< -o $@
