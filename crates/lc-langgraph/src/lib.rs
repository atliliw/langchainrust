#![warn(missing_docs)]
// crates/lc-langgraph/src/lib.rs
//! LangGraph - Graph-based orchestration framework for building stateful LLM applications
//!
//! LangGraph provides a low-level graph orchestration framework that enables:
//! - Stateful, long-running agent workflows
//! - Conditional routing and branching
//! - Subgraph composition
//! - Cycle support for iterative processes
//!
//! # Core Concepts
//!
//! - **StateGraph**: Main graph class that manages State, Nodes, and Edges
//! - **Node**: Execution unit that takes state and produces state updates
//! - **Edge**: Transition between nodes (fixed or conditional)
//! - **State**: Data structure that flows through the graph
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_langgraph::{StateGraph, GraphNode, StateSchema, START, END};
//! use serde::{Deserialize, Serialize};
//!
//! // Define state
//! #[derive(Serialize, Deserialize, Clone)]
//! struct MyState {
//!     messages: Vec<String>,
//!     count: usize,
//! }
//!
//! impl StateSchema for MyState {}
//!
//! // Create graph
//! let mut graph = StateGraph::<MyState>::new();
//!
//! // Add nodes
//! graph.add_node("process", |state: MyState| {
//!     MyState {
//!         messages: state.messages.clone(),
//!         count: state.count + 1,
//!     }
//! });
//!
//! // Add edges
//! graph.add_edge(START, "process");
//! graph.add_edge("process", END);
//!
//! // Compile and run
//! let compiled = graph.compile();
//! let result = compiled.invoke(MyState { messages: vec![], count: 0 }).await?;
//! ```

pub mod checkpointer;
/// Durable Postgres checkpointer (B2, `checkpoint-postgres` feature).
#[cfg(feature = "checkpoint-postgres")]
pub mod checkpointer_postgres;
/// Durable Redis checkpointer (B2, `checkpoint-redis` feature).
#[cfg(feature = "checkpoint-redis")]
pub mod checkpointer_redis;
/// Durable SQLite checkpointer (B2, `checkpoint-sqlite` feature).
#[cfg(feature = "checkpoint-sqlite")]
pub mod checkpointer_sqlite;
/// Unified resume / time-travel command (C6).
pub mod command;
pub mod compiled;
pub mod edge;
/// Graph error types and result aliases.
pub mod errors;
pub mod graph;
pub mod node;
pub mod persistence;
pub mod presets;
pub mod remote;
pub mod send;
pub mod state;
pub mod subgraph;

// Re-export core types
pub use checkpointer::{
    CheckpointData, CheckpointInfo, Checkpointer, FileCheckpointer, MemoryCheckpointer,
    PendingTask, RetainingCheckpointer, TerritoryCheckpointer, ThreadSafeMemoryCheckpointer,
    DEFAULT_THREAD,
};
pub use command::{interrupt, Command, ForkCommand, ResumeCommand};
pub use compiled::{
    CompiledGraph, DynamicInjection, DynamicPlanner, DynamicTask, ExecutionStep, GraphExecution,
    GraphFormat, GraphInvocation, ModeStreamEvent, ParallelBranch, ParallelInvocation,
    PendingInterrupt, StreamEvent, StreamMode,
};
pub use edge::{AsyncFunctionRouter, ConditionalEdge, EdgeTarget, FunctionRouter, GraphEdge};
pub use errors::{GraphError, GraphResult};
pub use graph::{GraphBuilder, StateGraph, END, START};
pub use node::{
    AsyncFn, AsyncNode, CustomStreamItem, GraphNode, InterruptibleNode, NodeConfig, NodeResult,
    StreamWriter, INTERRUPT_PAYLOAD_KEY, INTERRUPT_RESUME_KEY,
};
pub use persistence::{
    EdgeDefinition, EdgeType, FilePersistence, GraphDefinition, GraphPersistence,
    MemoryPersistence, NodeDefinition, NodeType, PersistenceError, RouterDefinition,
};
pub use presets::{
    create_react_agent, create_supervisor, create_swarm, ReactDecider, ReactDecision,
    ReactPresetConfig, ReactPresetState, ReactTool, ReactToolCall, SupervisorDecider,
    SupervisorPresetConfig, SupervisorPresetState, SupervisorRoute, SupervisorWorker,
    SwarmPresetAgent, SwarmPresetConfig, SwarmPresetDecision, SwarmPresetState,
};
pub use remote::{
    handle_invoke, RemoteGraphClient, RemoteGraphRequest, RemoteGraphResponse,
    RemoteGraphTransport, REMOTE_GRAPH_INVOKE_PATH,
};
pub use send::{Send, SendRouter, SEND_INDEX_KEY, SEND_NODE_KEY};
pub use state::{
    AgentState, AppendMessagesReducer, AppendReducer, AppendStepsReducer, MessageEntry,
    MessageRole, Reducer, ReplaceReducer, StateSchema, StateUpdate, StepEntry,
};
pub use subgraph::{
    SubgraphBuilder, SubgraphNode, SUBGRAPH_CHECKPOINT_KEY, SUBGRAPH_INTERRUPT_NODE_KEY,
    SUBGRAPH_PARENT_CHECKPOINT_KEY, SUBGRAPH_PARENT_NODE_KEY, SUBGRAPH_TERRITORY_KEY,
};

#[cfg(feature = "mongodb-persistence")]
pub use persistence::{MongoConfig, MongoPersistence};

#[cfg(feature = "checkpoint-postgres")]
pub use checkpointer_postgres::PostgresCheckpointer;
#[cfg(feature = "checkpoint-redis")]
pub use checkpointer_redis::RedisCheckpointer;
#[cfg(feature = "checkpoint-sqlite")]
pub use checkpointer_sqlite::SqliteCheckpointer;
