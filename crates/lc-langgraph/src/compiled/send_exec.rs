//! C3: execution of `Send` branches (dynamic fan-out + deterministic reduce).

use super::graph::CompiledGraph;
use super::types::{ExecutionStep, ParallelBranch};
use crate::errors::{GraphError, GraphResult};
use crate::node::NodeConfig;
use crate::send::{apply_send_input, Send, SEND_INDEX_KEY, SEND_NODE_KEY};
use crate::state::StateSchema;
use futures_util::future::join_all;
use futures_util::StreamExt;
use serde_json::json;

impl<S: StateSchema> CompiledGraph<S> {
    /// Runs every `Send` branch on its own state copy, honouring the fan-out
    /// concurrency bound, and returns results in declaration order.
    pub(super) async fn execute_sends(
        &self,
        sends: &[Send],
        state: &S,
        recursion_count: usize,
        limit: usize,
        base_config: &NodeConfig,
    ) -> GraphResult<Vec<(Send, ParallelBranch<S>)>> {
        let futures: Vec<_> = sends
            .iter()
            .enumerate()
            .map(|(index, send)| {
                let send = send.clone();
                async move {
                    let branch_name = send.node.clone();
                    let branch_state = apply_send_input(state, &send.input)?;
                    let mut config = self.node_config(limit, base_config, None);
                    config
                        .metadata
                        .insert(SEND_INDEX_KEY.to_string(), json!(index));
                    config
                        .metadata
                        .insert(SEND_NODE_KEY.to_string(), json!(branch_name));

                    let update = self
                        .run_node(&branch_state, &branch_name, recursion_count, config)
                        .await?;
                    let final_state = match &update.update {
                        Some(patch) => self.default_reducer.reduce(&branch_state, patch),
                        None => branch_state,
                    };
                    let steps = vec![ExecutionStep::node(branch_name.clone(), update.metadata)];
                    Ok::<_, GraphError>((
                        send,
                        ParallelBranch {
                            name: branch_name,
                            final_state,
                            steps,
                        },
                    ))
                }
            })
            .collect();

        let results = match self.max_concurrency {
            Some(max) => {
                futures_util::stream::iter(futures)
                    .buffered(max)
                    .collect()
                    .await
            }
            None => join_all(futures).await,
        };

        let mut branches = Vec::with_capacity(results.len());
        for result in results {
            branches.push(result?);
        }
        Ok(branches)
    }
}
