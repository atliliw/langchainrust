//! GroupChat example — a multi-round roundtable with a shared transcript.
//!
//! Runs fully offline with mock agents; no API key is required.
//! Replace any `MockAgent` with a real leaf agent to go live:
//!
//! ```rust,ignore
//! let researcher = Arc::new(TaskAdapter::new(Arc::new(research_executor)));
//! let participant = GroupParticipant::new("Researcher", researcher).with_role("fact finder");
//! ```
//!
//! # Run
//! ```bash
//! cargo run --example agent_group_chat
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, GroupChat, GroupChatConfig, GroupParticipant, Orchestrator, RunContext,
    SpeakerSelector, Termination,
};
use std::sync::Arc;

/// A deterministic stand-in for a real agent (`Arc<dyn Orchestrator<...>>`).
struct MockAgent {
    role: &'static str,
    reply: &'static str,
}

#[async_trait]
impl Orchestrator for MockAgent {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        println!(
            "  -> {} received a {} byte prompt (transcript included)",
            self.role,
            task.objective.len()
        );
        Ok(self.reply.to_string())
    }
}

fn agent(
    role: &'static str,
    reply: &'static str,
) -> Arc<dyn Orchestrator<Input = AgentTask, Output = String>> {
    Arc::new(MockAgent { role, reply })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== GroupChat roundtable example ===\n");

    // Every participant sees the whole transcript, unlike a fixed pipeline.
    let participants = vec![
        GroupParticipant::new(
            "Planner",
            agent(
                "planner",
                "Plan: (1) define reranking, (2) compare BM25 with a cross-encoder, \
                 (3) give a recommendation.",
            ),
        )
        .with_role("break the objective into steps"),
        GroupParticipant::new(
            "Researcher",
            agent(
                "researcher",
                "Facts: a cross-encoder reranks a shortlist and usually improves nDCG@10, \
                 at extra latency.",
            ),
        )
        .with_role("supply facts"),
        GroupParticipant::new(
            "Critic",
            agent(
                "critic",
                "Risk: latency and cost may dominate on small corpora; measure before adopting.",
            ),
        )
        .with_role("find weaknesses"),
        GroupParticipant::new(
            "Writer",
            agent(
                "writer",
                "Answer: rerank when the first stage is cheap and recall@k is already high; \
                 otherwise fix retrieval first.",
            ),
        )
        .with_role("write the final answer"),
    ];

    let chat = GroupChat::new(
        participants,
        GroupChatConfig {
            max_rounds: 4,
            selector: SpeakerSelector::RoundRobin,
            termination: Termination::MaxRounds,
        },
    )?;

    let result = chat
        .run_detailed(
            AgentTask::new("Should we add a reranker to our RAG pipeline?"),
            &RunContext::new("example-trace"),
        )
        .await?;

    println!();
    for message in &result.transcript {
        println!(
            "[round {}] {}: {}",
            message.round, message.speaker, message.content
        );
    }
    println!("\nRounds: {}", result.rounds);
    println!("Final answer: {}", result.answer);

    println!("\nNext steps:");
    println!(
        "- Wrap a real executor with TaskAdapter: \
         GroupParticipant::new(\"Researcher\", Arc::new(TaskAdapter::new(Arc::new(executor))))."
    );
    println!(
        "- Use SpeakerSelector::llm(router) for model-chosen turn-taking; \
         a FINISH decision ends the discussion."
    );
    println!(
        "- Use Termination::Consensus {{ threshold: 1.0 }} to stop early when the \
         last two replies agree (or a participant emits PASS)."
    );

    Ok(())
}
