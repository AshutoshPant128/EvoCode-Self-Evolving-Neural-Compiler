import subprocess
import shutil
import os


def _find_tool(name):
    """Find an LLVM tool, checking versioned names (e.g., opt-14, opt-15)."""
    # Check unversioned first
    path = shutil.which(name)
    if path:
        return path
    # Check versioned (common on Ubuntu/Debian)
    for ver in range(20, 10, -1):
        path = shutil.which(f"{name}-{ver}")
        if path:
            return path
    return name  # fallback, will fail if not found


# Cache tool paths
_OPT = _find_tool("opt")
_CLANG = _find_tool("clang")


def compile_c(source_file, output_file, opt_level="-O0"):
    """Compile a C source file with the given optimization level."""
    cmd = ["clang", opt_level, source_file, "-o", output_file, "-lm"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Compilation failed: {result.stderr}")
    return True


def generate_llvm_ir(source_file, ir_file, opt_level="-O0"):
    """Generate LLVM IR (.ll) from a C source file."""
    cmd = [
        "clang",
        "-S",
        "-emit-llvm",
        opt_level,
        source_file,
        "-o",
        ir_file
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"IR generation failed: {result.stderr}")
    return True


def run_opt_pass(ir_input, pass_name, ir_output):
    """
    Run a single LLVM opt pass on an IR file.
    Supports both legacy pass names (-mem2reg) and new PM syntax (--passes=mem2reg).
    """
    # Try new pass manager first (LLVM >= 15)
    cmd_new = [_OPT, f"--passes={pass_name}", "-S", ir_input, "-o", ir_output]
    result = subprocess.run(cmd_new, capture_output=True, text=True)
    if result.returncode == 0:
        return True

    # Fallback to legacy pass manager
    cmd_legacy = [_OPT, f"-{pass_name}", "-S", ir_input, "-o", ir_output]
    result = subprocess.run(cmd_legacy, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"opt pass '{pass_name}' failed: {result.stderr}")
    return True


def compile_ir_to_binary(ir_file, output_file):
    """Compile LLVM IR directly to a binary."""
    cmd = ["clang", ir_file, "-o", output_file, "-lm"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"IR compilation failed: {result.stderr}")
    return True


def count_ir_instructions(ir_file):
    """Count the number of LLVM IR instructions in a file (proxy for code size)."""
    count = 0
    try:
        with open(ir_file) as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith(';') and not stripped.startswith('!') \
                   and not stripped.startswith('declare') and not stripped.startswith('attributes') \
                   and not stripped.startswith('source_filename') and not stripped.startswith('target'):
                    count += 1
    except Exception:
        pass
    return count

