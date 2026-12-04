//! Prints the generated provider capability matrix.
//!
//! `cargo run -p lc-providers --example capability_matrix`

fn main() {
    print!("{}", lc_providers::capability_matrix_markdown());
}
