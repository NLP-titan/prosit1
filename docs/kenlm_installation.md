# KenLM Installation Guide

KenLM is a fast language model toolkit that supports Modified Kneser-Ney smoothing.

## Linux (Ubuntu/Debian)

### 1. Install Dependencies

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev
```

### 2. Clone and Build KenLM

```bash
# Clone the repository
git clone https://github.com/kpu/kenlm.git /tmp/kenlm

# Create build directory
cd /tmp/kenlm
mkdir -p build
cd build

# Build
cmake ..
make -j$(nproc)
```

### 3. Verify Installation

```bash
# Check if lmplz binary exists
/tmp/kenlm/build/bin/lmplz --help
```

### 4. Install Python Bindings

```bash
pip install https://github.com/kpu/kenlm/archive/master.zip
```

Or if you have the repo cloned:

```bash
pip install /tmp/kenlm
```

---

## Windows

### Option 1: WSL (Recommended)

The easiest approach on Windows is to use Windows Subsystem for Linux (WSL):

1. Install WSL2: Open PowerShell as admin and run:
   ```powershell
   wsl --install
   ```

2. Restart your computer

3. Open Ubuntu from the Start menu and follow the Linux instructions above

### Option 2: Native Windows Build

Building natively on Windows is more complex but possible:

#### Prerequisites

1. **Install Visual Studio Build Tools**
   - Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Select "Desktop development with C++"

2. **Install CMake**
   - Download from: https://cmake.org/download/
   - Add to PATH during installation

3. **Install Boost**
   - Download prebuilt binaries from: https://sourceforge.net/projects/boost/files/boost-binaries/
   - Or use vcpkg:
     ```powershell
     git clone https://github.com/Microsoft/vcpkg.git
     cd vcpkg
     .\bootstrap-vcpkg.bat
     .\vcpkg install boost:x64-windows
     ```

4. **Install zlib** (via vcpkg)
   ```powershell
   .\vcpkg install zlib:x64-windows
   ```

#### Build KenLM

```powershell
# Clone repository
git clone https://github.com/kpu/kenlm.git
cd kenlm

# Create build directory
mkdir build
cd build

# Configure with CMake (adjust paths as needed)
cmake .. -DCMAKE_TOOLCHAIN_FILE=[path to vcpkg]/scripts/buildsystems/vcpkg.cmake

# Build
cmake --build . --config Release
```

#### Python Bindings on Windows

```powershell
# May need to set environment variables for Boost
set BOOST_ROOT=C:\path\to\boost
set BOOST_LIBRARYDIR=C:\path\to\boost\lib

pip install https://github.com/kpu/kenlm/archive/master.zip
```

### Option 3: Conda (Cross-platform)

```bash
conda install -c conda-forge kenlm
```

---

## Troubleshooting

### "Boost not found" error

- **Linux**: Ensure `libboost-all-dev` is installed
- **Windows**: Set `BOOST_ROOT` and `BOOST_LIBRARYDIR` environment variables

### "lmplz: command not found"

Add KenLM to your PATH:

```bash
# Linux
export PATH=$PATH:/tmp/kenlm/build/bin

# Or add to ~/.bashrc for persistence
echo 'export PATH=$PATH:/tmp/kenlm/build/bin' >> ~/.bashrc
```

### Python import error

If `import kenlm` fails:

```bash
# Reinstall with verbose output to see errors
pip install -v https://github.com/kpu/kenlm/archive/master.zip
```

### Memory errors during build

Reduce parallel jobs:

```bash
make -j2  # Instead of make -j$(nproc)
```

---

## Usage Example

### Training a model

```bash
# Train a 3-gram model with Modified Kneser-Ney smoothing
/tmp/kenlm/build/bin/lmplz -o 3 < corpus.txt > model.arpa
```

### Python usage

```python
import kenlm

model = kenlm.Model('model.arpa')
sentence = 'this is a test sentence'

# Get log10 probability
score = model.score(sentence, bos=True, eos=True)
print(f"Log10 probability: {score}")
```

---

## References

- KenLM GitHub: https://github.com/kpu/kenlm
- KenLM Documentation: https://kheafield.com/code/kenlm/
