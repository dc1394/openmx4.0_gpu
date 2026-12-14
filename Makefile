# Compatibility shortcuts only. All build rules belong to CMake.
BACKEND ?= CUDA
BUILD_DIR ?= build/$(shell printf '%s' '$(BACKEND)' | tr '[:upper:]' '[:lower:]')
JOBS ?= 4
CMAKE ?= cmake
CMAKE_OPTIONS ?=

.PHONY: all configure test clean install
all: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel "$(JOBS)"

configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DOPENMX_GPU_BACKEND="$(BACKEND)" -DOPENMX_BUILD_JOBS="$(JOBS)" $(CMAKE_OPTIONS)

test: all
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure

clean:
	$(CMAKE) --build "$(BUILD_DIR)" --target clean

install: all
	$(CMAKE) --install "$(BUILD_DIR)"
