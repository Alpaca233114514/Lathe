# Lathe C++17 Vectorized Environment & Tools Makefile (Linux / WSL / Colab)
CXX ?= g++
CXXFLAGS_ENV ?= -std=c++17 -O3 -shared -fPIC -fopenmp -I../kit -I.
CXXFLAGS_BIN ?= -std=c++17 -O2 -I../kit -I.
BIN_DIR ?= ../bin

.PHONY: all env env_v9 absorb arena clean

all: env absorb arena

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

env: $(BIN_DIR)/libstorm_env_v95.so

$(BIN_DIR)/libstorm_env_v95.so: storm_env_v95_break600.cpp storm_feat_v9_finedyn.hpp storm_opp.hpp ../kit/dart.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_ENV) storm_env_v95_break600.cpp -ldl -o $@

env_v9: $(BIN_DIR)/libstorm_env_v9.so

$(BIN_DIR)/libstorm_env_v9.so: storm_env_v9_finedyn.cpp storm_feat_v9_finedyn.hpp storm_opp.hpp ../kit/dart.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_ENV) storm_env_v9_finedyn.cpp -ldl -o $@

absorb: $(BIN_DIR)/replay_to_absorption_v10

$(BIN_DIR)/replay_to_absorption_v10: replay_to_absorption_v10.cpp storm_feat_v9_finedyn.hpp ../kit/dart.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_BIN) replay_to_absorption_v10.cpp -o $@

arena: $(BIN_DIR)/arena

$(BIN_DIR)/arena: ../kit/arena.cpp ../kit/dart.hpp | $(BIN_DIR)
	$(CXX) -std=c++17 -O2 -I../kit ../kit/arena.cpp -o $@

clean:
	rm -rf $(BIN_DIR)/libstorm_env_v95.so $(BIN_DIR)/libstorm_env_v9.so $(BIN_DIR)/replay_to_absorption_v10 $(BIN_DIR)/arena
