//! `lc` — command-line interface for langchainrust.
//!
//! Commands:
//! - `lc init <path>`   scaffold a new project (chat / agent / rag)
//! - `lc run`           run the current project (`cargo run` passthrough)
//! - `lc serve`         serve an OpenAI-compatible endpoint
//! - `lc eval`          run an evaluation over a JSONL dataset
//! - `lc ledger`        inspect a run's decision ledger (show / explain)
//! - `lc runs`          inspect, replay, fork and compare durable runs (0.35.0)

use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod eval;
mod init;
mod ledger;
mod run;
mod runs;
mod serve;

#[derive(Parser)]
#[command(
    name = "lc",
    version,
    about = "langchainrust CLI — init, run, serve, eval"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scaffold a new project and print how to run it.
    Init {
        /// Target directory (must be empty or non-existent).
        path: PathBuf,
        /// Template to scaffold: chat | agent | rag.
        #[arg(long, default_value = "agent", value_parser = ["chat", "agent", "rag"])]
        template: String,
        /// Model provider (currently only openai).
        #[arg(long, default_value = "openai", value_parser = ["openai"])]
        provider: String,
    },
    /// Run the current project (locates the nearest Cargo.toml, then `cargo run`).
    Run {
        /// Arguments forwarded to the program.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Serve an OpenAI-compatible endpoint.
    Serve {
        /// Bind port (bound to 127.0.0.1).
        #[arg(long, default_value = "8080")]
        port: u16,
        /// Model id advertised by /v1/models and used for completions.
        #[arg(long)]
        model: Option<String>,
        /// Backend to serve: model | agent | chain.
        #[arg(long, default_value = "model", value_parser = ["model", "agent", "chain"])]
        backend: String,
        /// Optional Bearer token; when set, every request must carry `Authorization: Bearer <token>`.
        #[arg(long)]
        auth: Option<String>,
        /// Optional port for a sidecar MCP stateless HTTP server (serves `Calculator`).
        #[arg(long)]
        mcp_port: Option<u16>,
        /// Optional port for a sidecar A2A agent server (serves an `LLMChain`).
        #[arg(long)]
        a2a_port: Option<u16>,
    },
    /// Evaluate a JSONL dataset and write a JSON report.
    Eval {
        /// Dataset path: JSONL with {"input","expected"[,"actual"]} per line.
        #[arg(long)]
        dataset: PathBuf,
        /// Output report path.
        #[arg(long)]
        output: PathBuf,
        /// Scoring metric: exact | distance.
        #[arg(long, value_enum, default_value = "exact")]
        scorer: eval::Scorer,
    },
    /// Inspect a run's decision ledger.
    Ledger {
        #[command(subcommand)]
        command: LedgerCommand,
    },
    /// Inspect, replay, fork and compare durable run journals (0.35.0).
    Runs {
        #[command(subcommand)]
        command: RunsCommand,
    },
}

#[derive(Subcommand)]
enum RunsCommand {
    /// List every run in the journal directory.
    List {
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
    /// Print every recorded event of one run.
    Show {
        /// Run id to inspect.
        run_id: String,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
    /// Rebuild a run from its journal without calling a model or a tool.
    Replay {
        /// Run id to replay.
        run_id: String,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
    /// Print the first divergence between two runs.
    Diff {
        /// Left run id.
        left: String,
        /// Right run id.
        right: String,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
    /// Fork a run at a sequence number and print the new run id.
    Fork {
        /// Source run id.
        run_id: String,
        /// Copy every applied step with `seq <= from_seq`.
        #[arg(long)]
        from_seq: u64,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
}

#[derive(Subcommand)]
enum LedgerCommand {
    /// Print the decision ledger for one run.
    Show {
        /// Run id to inspect.
        run_id: String,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
    /// Print a plain-language summary of the decision chain.
    Explain {
        /// Run id to inspect.
        run_id: String,
        /// Directory holding the per-run JSONL files.
        #[arg(long, default_value = "./runs")]
        dir: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Init {
            path,
            template,
            provider,
        } => init::run(&path, &template, &provider),
        Command::Run { args } => run::run(&args),
        Command::Serve {
            port,
            model,
            backend,
            auth,
            mcp_port,
            a2a_port,
        } => {
            serve::run(
                port,
                model.as_deref(),
                &backend,
                auth.as_deref(),
                mcp_port,
                a2a_port,
            )
            .await
        }
        Command::Eval {
            dataset,
            output,
            scorer,
        } => eval::run(&dataset, &output, scorer).await,
        Command::Ledger { command } => match command {
            LedgerCommand::Show { run_id, dir } => ledger::show(&dir, &run_id).await,
            LedgerCommand::Explain { run_id, dir } => ledger::explain(&dir, &run_id).await,
        },
        Command::Runs { command } => match command {
            RunsCommand::List { dir } => runs::list(&dir).await,
            RunsCommand::Show { run_id, dir } => runs::show(&dir, &run_id).await,
            RunsCommand::Replay { run_id, dir } => runs::replay(&dir, &run_id).await,
            RunsCommand::Diff { left, right, dir } => runs::diff(&dir, &left, &right).await,
            RunsCommand::Fork {
                run_id,
                from_seq,
                dir,
            } => runs::fork(&dir, &run_id, from_seq).await,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorer_rejects_unknown_values_before_execution() {
        let result = Cli::try_parse_from([
            "lc",
            "eval",
            "--dataset",
            "input.jsonl",
            "--output",
            "report.json",
            "--scorer",
            "distnace",
        ]);
        let error = match result {
            Err(error) => error.to_string(),
            Ok(_) => panic!("invalid scorer accepted"),
        };
        assert!(error.contains("exact"));
        assert!(error.contains("distance"));
    }

    #[test]
    fn serve_rejects_unknown_backend_before_starting() {
        let result = Cli::try_parse_from(["lc", "serve", "--backend", "agnet"]);
        let error = match result {
            Err(error) => error.to_string(),
            Ok(_) => panic!("invalid backend accepted"),
        };
        assert!(error.contains("model"));
        assert!(error.contains("agent"));
        assert!(error.contains("chain"));
    }

    #[test]
    fn serve_accepts_known_backends() {
        for backend in ["model", "agent", "chain"] {
            assert!(
                Cli::try_parse_from(["lc", "serve", "--backend", backend]).is_ok(),
                "backend {backend} should parse"
            );
        }
    }
}
