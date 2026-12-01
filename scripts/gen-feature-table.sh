#!/usr/bin/env bash
# Generate a Markdown table from the facade crate's `[features]` section.
#
# Usage:
#   scripts/gen-feature-table.sh           # print the table to stdout
#   scripts/gen-feature-table.sh --check   # fail if book/src/installation.md
#                                          # does not document a listed feature
#
# --check is CI-safe: it needs only bash + grep/awk (no cargo, no network,
# no build). It is *not* wired into CI here; run it in the docs job or in a
# pre-release gate once the installation table is up to date.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${REPO_ROOT}/crates/lc/Cargo.toml"
DOC="${REPO_ROOT}/book/src/installation.md"

usage() {
    cat <<'EOF'
Usage: scripts/gen-feature-table.sh [--check]

  (no arguments)  Print a Markdown table of every feature in
                  crates/lc/Cargo.toml [features] (the `default`
                  pseudo-feature is omitted).
  --check         Exit non-zero if book/src/installation.md does not
                  document a listed feature as a `code span`.
  -h, --help      Show this help.

The parser is deliberately dependency-free: awk reads the [features] block,
strips comments, and skips `default`. Features are emitted in manifest order.
EOF
}

# Emits "name<TAB>definition" lines from the [features] section.
list_features() {
    if [[ ! -f "$MANIFEST" ]]; then
        echo "gen-feature-table: manifest not found: $MANIFEST" >&2
        exit 1
    fi

    awk '
        /^\[features\][[:space:]]*$/ { in_features = 1; next }
        /^\[/ { in_features = 0 }
        in_features {
            line = $0
            sub(/#.*/, "", line)
            if (index(line, "=") == 0) next
            eq = index(line, "=")
            name = substr(line, 1, eq - 1)
            definition = substr(line, eq + 1)
            gsub(/^[[:space:]]+/, "", name)
            gsub(/[[:space:]]+$/, "", name)
            gsub(/^[[:space:]]+/, "", definition)
            gsub(/[[:space:]]+$/, "", definition)
            if (name == "" || name == "default") next
            print name "\t" definition
        }
    ' "$MANIFEST"
}

print_table() {
    echo "| Feature | Cargo.toml definition |"
    echo "|---------|-----------------------|"
    while IFS=$'\t' read -r name definition; do
        [[ -n "$name" ]] || continue
        # Keep the table well-formed even if a definition ever contains '|'.
        definition="${definition//|/\\|}"
        printf '| `%s` | `%s` |\n' "$name" "$definition"
    done < <(list_features)
}

check_docs() {
    if [[ ! -f "$DOC" ]]; then
        echo "gen-feature-table: documentation not found: $DOC" >&2
        exit 1
    fi

    local missing=0
    while IFS=$'\t' read -r name _definition; do
        [[ -n "$name" ]] || continue
        if ! grep -Fq "\`${name}\`" "$DOC"; then
            echo "gen-feature-table: feature not documented: ${name}" >&2
            missing=$((missing + 1))
        fi
    done < <(list_features)

    if (( missing > 0 )); then
        echo "gen-feature-table: ${missing} feature(s) missing from ${DOC#"$REPO_ROOT"/}" >&2
        echo "gen-feature-table: add the rows (or update the [features] section if stale)" >&2
        exit 1
    fi

    echo "gen-feature-table: all features documented in ${DOC#"$REPO_ROOT"/}"
}

case "${1:-}" in
    "")
        print_table
        ;;
    --check)
        check_docs
        ;;
    -h|--help)
        usage
        ;;
    *)
        echo "gen-feature-table: unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
esac
