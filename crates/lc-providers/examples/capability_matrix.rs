//! Prints the generated provider capability matrix.
//!
//! Regenerate the committed document with:
//! `cargo run -p lc-providers --example capability_matrix > docs/providers-matrix.md`

fn main() {
    print!("{}", lc_providers::capability_matrix_markdown());
}
