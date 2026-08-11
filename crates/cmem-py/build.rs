fn main() {
    // On macOS, Python extension modules must be linked with
    // `-undefined dynamic_lookup` (symbols resolve against the hosting
    // interpreter at import time). maturin does this itself; this makes
    // plain `cargo build`/`clippy` on the workspace work too.
    pyo3_build_config::add_extension_module_link_args();
}
