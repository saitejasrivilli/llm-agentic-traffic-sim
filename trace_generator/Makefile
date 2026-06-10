CXX      = g++
CXXFLAGS = -O2 -std=c++17 -Wall

.PHONY: all clean

all: generator

generator: generator.cpp
	$(CXX) $(CXXFLAGS) -o generator generator.cpp
	@echo "Built: trace_generator/generator"

clean:
	rm -f generator
