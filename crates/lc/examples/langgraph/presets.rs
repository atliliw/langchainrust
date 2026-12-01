//! Prebuilt agent graphs (C1): ReAct, Supervisor, and Swarm.
//!
//! Each preset is assembled from ordinary `StateGraph` nodes and edges; the
//! model/tool dependencies are mocks, so the example runs offline.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_presets
//! ```

use async_trait::async_trait;
use langchainrust::{
    create_react_agent, create_supervisor, create_swarm, GraphError, GraphResult, ReactDecider,
    ReactDecision, ReactPresetConfig, ReactPresetState, ReactTool, SupervisorDecider,
    SupervisorPresetConfig, SupervisorPresetState, SupervisorRoute, SupervisorWorker,
    SwarmPresetAgent, SwarmPresetConfig, SwarmPresetDecision, SwarmPresetState,
};
use std::sync::{Arc, Mutex};

// ── ReAct ──

struct Calculator;

#[async_trait]
impl ReactTool for Calculator {
    async fn call(&self, input: &str) -> GraphResult<String> {
        Ok(format!("{input} = 4"))
    }
}

struct ReactMock {
    decisions: Mutex<Vec<ReactDecision>>,
}

#[async_trait]
impl ReactDecider for ReactMock {
    async fn decide(&self, state: &ReactPresetState) -> GraphResult<ReactDecision> {
        if let Some(decision) = self
            .decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(decision);
        }
        Ok(ReactDecision::Finish {
            answer: format!(
                "final answer after {} tool round(s): {}",
                state.iterations,
                state
                    .scratchpad
                    .last()
                    .cloned()
                    .unwrap_or_else(|| "none".to_string())
            ),
        })
    }
}

// ── Supervisor ──

struct RouterMock {
    routes: Mutex<Vec<SupervisorRoute>>,
}

#[async_trait]
impl SupervisorDecider for RouterMock {
    async fn route(
        &self,
        _state: &SupervisorPresetState,
        _workers: &[String],
    ) -> GraphResult<SupervisorRoute> {
        Ok(self
            .routes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| SupervisorRoute::Finish {
                answer: "supervisor done".to_string(),
            }))
    }
}

struct MathWorker;

#[async_trait]
impl SupervisorWorker for MathWorker {
    async fn run(&self, instruction: &str, _scratchpad: &[String]) -> GraphResult<String> {
        Ok(format!("computed ({instruction})"))
    }
}

// ── Swarm ──

struct SwarmMock {
    decisions: Mutex<Vec<SwarmPresetDecision>>,
}

#[async_trait]
impl SwarmPresetAgent for SwarmMock {
    async fn act(&self, _state: &SwarmPresetState) -> GraphResult<SwarmPresetDecision> {
        Ok(self
            .decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| SwarmPresetDecision::Finish {
                answer: "swarm done".to_string(),
            }))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Prebuilt agent graphs ===\n");

    // ReAct: call a tool once, then finish.
    let react = create_react_agent(
        Arc::new(ReactMock {
            decisions: Mutex::new(vec![ReactDecision::Call {
                tool: "calc".to_string(),
                input: "2+2".to_string(),
            }]),
        }),
        std::collections::HashMap::from([(
            "calc".to_string(),
            Arc::new(Calculator) as Arc<dyn ReactTool>,
        )]),
        ReactPresetConfig::new(4),
    )?;
    let result = react.invoke(ReactPresetState::new("what is 2+2?")).await?;
    println!("ReAct answer     : {:?}", result.final_state.answer);
    println!("ReAct scratchpad : {:?}", result.final_state.scratchpad);

    // Supervisor: one assignment, then finish.
    let supervisor = create_supervisor(
        Arc::new(RouterMock {
            routes: Mutex::new(vec![
                SupervisorRoute::Finish {
                    answer: "supervisor done".to_string(),
                },
                SupervisorRoute::Worker {
                    name: "math".to_string(),
                    instruction: "6*7".to_string(),
                },
            ]),
        }),
        std::collections::HashMap::from([(
            "math".to_string(),
            Arc::new(MathWorker) as Arc<dyn SupervisorWorker>,
        )]),
        SupervisorPresetConfig::new(4),
    )?;
    let result = supervisor
        .invoke(SupervisorPresetState::new("compute 6*7"))
        .await?;
    println!("\nSupervisor answer: {:?}", result.final_state.answer);
    println!("Supervisor trace : {:?}", result.final_state.scratchpad);

    // Swarm: A hands off to B, B finishes.
    let swarm = create_swarm(
        std::collections::HashMap::from([
            (
                "A".to_string(),
                Arc::new(SwarmMock {
                    decisions: Mutex::new(vec![SwarmPresetDecision::Handoff {
                        to: "B".to_string(),
                        message: "take over".to_string(),
                    }]),
                }) as Arc<dyn SwarmPresetAgent>,
            ),
            (
                "B".to_string(),
                Arc::new(SwarmMock {
                    decisions: Mutex::new(vec![SwarmPresetDecision::Finish {
                        answer: "B handled it".to_string(),
                    }]),
                }) as Arc<dyn SwarmPresetAgent>,
            ),
        ]),
        SwarmPresetConfig::new("A", 4),
    )?;
    let result = swarm
        .invoke(SwarmPresetState::new("handoff demo", "A"))
        .await?;
    println!("\nSwarm answer     : {:?}", result.final_state.answer);
    println!("Swarm handoffs   : {}", result.final_state.handoffs);
    println!("Swarm trace      : {:?}", result.final_state.scratchpad);

    // Unknown swarm target is a routing error, not a silent stop.
    let broken = create_swarm(
        std::collections::HashMap::from([(
            "A".to_string(),
            Arc::new(SwarmMock {
                decisions: Mutex::new(vec![SwarmPresetDecision::Handoff {
                    to: "missing".to_string(),
                    message: "gone".to_string(),
                }]),
            }) as Arc<dyn SwarmPresetAgent>,
        )]),
        SwarmPresetConfig::new("A", 2),
    )?;
    match broken.invoke(SwarmPresetState::new("broken", "A")).await {
        Err(GraphError::RoutingError(message)) => {
            println!("\nunknown target rejected: {message}")
        }
        other => println!("\nunexpected result: {other:?}"),
    }

    Ok(())
}
