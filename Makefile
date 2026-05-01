CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -pedantic
LDFLAGS ?=
LDLIBS ?= -lm

TARGET := fqhe52_sim
SRC := src/main.c

.PHONY: all clean plot-example plot-latest

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDFLAGS) $(LDLIBS)

plot-example:
	python3 tools/plot_csvs.py

plot-latest:
	python3 tools/plot_csvs.py --phase phase_diagram.csv --landscape landscape.csv --out visualization.png

clean:
	rm -f $(TARGET)
