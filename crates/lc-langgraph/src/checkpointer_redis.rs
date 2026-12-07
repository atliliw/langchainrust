//! Redis-backed checkpointer (B2, 0.22.4, `checkpoint-redis` feature).
//!
//! Fast durable (when Redis persistence is enabled) checkpoint storage shared
//! by many processes. Keys belonging to one thread are pinned to one Redis
//! Cluster hash slot with the `{thread_id}` hashtag, so the layout works on
//! both standalone and clustered deployments.
//!
//! Key layout:
//!
//! ```text
//! lc:cp:{thread}:seq         STRING  monotonic per-thread save counter (INCR)
//! lc:cp:{thread}:index       ZSET    checkpoint id scored by save sequence
//! lc:cp:{thread}:cp:{id}     HASH    state / version / ts / recursion_count
//! ```
//!
//! The `update_state` compare-and-set runs as a single server-side Lua script
//! (`EVAL` is atomic in Redis): the version is checked and bumped without a
//! WATCH/MULTI round trip, so two concurrent editors on different machines
//! cannot both succeed against the same base version.

use async_trait::async_trait;
use redis::aio::MultiplexedConnection;
use redis::{AsyncCommands, Client};
use uuid::Uuid;

use crate::checkpointer::{CheckpointInfo, Checkpointer, PendingTask};
use crate::errors::{GraphError, GraphResult};
use crate::state::StateSchema;

/// Atomic compare-and-set edit.
///
/// Returns `{1, new_version}` on success, `{0, current_version}` on a version
/// mismatch, `{-1, 0}` when the checkpoint hash does not exist.
const UPDATE_SCRIPT: &str = r#"
local key = KEYS[1]
if redis.call('EXISTS', key) == 0 then
    return {-1, 0}
end
local current = tonumber(redis.call('HGET', key, 'version'))
if current ~= tonumber(ARGV[1]) then
    return {0, current}
end
-- B4: do NOT refresh `ts` — `last()` (highest zset score by save seq) must keep
-- reflecting save order, not edit order.
redis.call('HSET', key, 'state', ARGV[2])
local new_version = redis.call('HINCRBY', key, 'version', 1)
return {1, new_version}
"#;

/// Atomically returns the newest still-present pending record for a thread.
///
/// FA-96 follow-up: reading `ZREVRANGE` and then `HGETALL` in two commands left
/// a window where the selected run could be cleared, making `pending_task`
/// report `None` even though older pending runs still exist. The script walks
/// the index newest-first and returns the first hash that exists, all in one
/// server-side step.
///
/// `KEYS` = pending index. `ARGV[1]` = pending key prefix
/// (`lc:cp:{thread}:pending:`).
const PENDING_READ_SCRIPT: &str = r#"
local ids = redis.call('ZREVRANGE', KEYS[1], 0, -1)
for _, id in ipairs(ids) do
    local key = ARGV[1] .. id
    if redis.call('EXISTS', key) == 1 then
        return redis.call('HMGET', key, 'thread_id', 'node', 'run_id', 'seq', 'created_at')
    end
end
return nil
"#;

/// Atomic checkpoint insert: reserve the next per-thread sequence, write the
/// checkpoint hash and index it in one server-side step.
///
/// FA-135: keeping `INCR` inside the same atomic unit as the index write means
/// a concurrent [`RedisCheckpointer::clear_for_thread`] cannot reset the
/// sequence *between* them and leave a re-indexed checkpoint whose score is
/// out of order relative to later saves.
///
/// `KEYS` = seq, checkpoint hash, index. `ARGV` = id, state, ts,
/// recursion_count, thread_id, parent_id.
const INSERT_SCRIPT: &str = r#"
local seq = redis.call('INCR', KEYS[1])
redis.call('HSET', KEYS[2],
    'state', ARGV[2],
    'version', '1',
    'ts', ARGV[3],
    'recursion_count', ARGV[4],
    'thread_id', ARGV[5],
    'parent_id', ARGV[6])
redis.call('ZADD', KEYS[3], seq, ARGV[1])
return seq
"#;

/// Atomic thread clear: snapshot the index and delete every checkpoint hash,
/// the index, and the sequence counter in one server-side step.
///
/// FA-135: because saves use [`INSERT_SCRIPT`], a concurrent save either fully
/// precedes this script (and is deleted with the rest) or fully follows it (and
/// remains reachable with a fresh sequence value). The read+delete can no
/// longer interleave with a save and orphan its checkpoint.
///
/// `KEYS` = index, seq. `ARGV` = checkpoint-key prefix.
const CLEAR_SCRIPT: &str = r#"
local index = KEYS[1]
local seq = KEYS[2]
local prefix = ARGV[1]
local ids = redis.call('ZRANGE', index, 0, -1)
for i = 1, #ids do
    redis.call('DEL', prefix .. ids[i])
end
redis.call('DEL', index)
redis.call('DEL', seq)
return #ids
"#;

/// Checkpointer persisting checkpoints to Redis.
pub struct RedisCheckpointer<S: StateSchema> {
    conn: MultiplexedConnection,
    thread_id: String,
    update_script: redis::Script,
    insert_script: redis::Script,
    clear_script: redis::Script,
    _phantom: std::marker::PhantomData<S>,
}

impl<S: StateSchema> RedisCheckpointer<S> {
    /// Opens a multiplexed connection to `url`
    /// (e.g. `redis://127.0.0.1:6379/`) and returns a checkpointer scoped to
    /// `thread_id`.
    pub async fn connect(url: &str, thread_id: impl Into<String>) -> GraphResult<Self> {
        let client = Client::open(url)
            .map_err(|e| GraphError::CheckpointError(format!("invalid redis url: {e}")))?;
        let conn = client
            .get_multiplexed_async_connection()
            .await
            .map_err(redis_err)?;
        Self::with_connection(conn, thread_id).await
    }

    /// Wraps an existing multiplexed connection (e.g. one built with custom
    /// TLS or sentinel configuration).
    pub async fn with_connection(
        conn: MultiplexedConnection,
        thread_id: impl Into<String>,
    ) -> GraphResult<Self> {
        let thread_id = thread_id.into();
        if thread_id.is_empty() {
            return Err(GraphError::CheckpointError(
                "thread_id must not be empty".to_string(),
            ));
        }
        Ok(Self {
            conn,
            thread_id,
            update_script: redis::Script::new(UPDATE_SCRIPT),
            insert_script: redis::Script::new(INSERT_SCRIPT),
            clear_script: redis::Script::new(CLEAR_SCRIPT),
            _phantom: std::marker::PhantomData,
        })
    }

    /// Thread (workflow/conversation) this checkpointer is scoped to.
    pub fn thread_id(&self) -> &str {
        &self.thread_id
    }

    fn seq_key(thread: &str) -> String {
        format!("lc:cp:{{{thread}}}:seq")
    }

    fn index_key(thread: &str) -> String {
        format!("lc:cp:{{{thread}}}:index")
    }

    fn checkpoint_prefix(thread: &str) -> String {
        format!("lc:cp:{{{thread}}}:cp:")
    }

    fn checkpoint_key(thread: &str, id: &str) -> String {
        format!("{}{id}", Self::checkpoint_prefix(thread))
    }

    /// AGENT-08 / FA-96 pending-task record: one hash per (thread, run), in the
    /// same Redis Cluster hash slot as the thread's checkpoints (`{thread}`
    /// hashtag). The per-thread ZSET index makes `pending_task(thread)` return
    /// the newest record without scanning run keys.
    fn pending_prefix(thread: &str) -> String {
        format!("lc:cp:{{{thread}}}:pending:")
    }

    fn pending_key(thread: &str, run_id: &str) -> String {
        format!("{}{run_id}", Self::pending_prefix(thread))
    }

    /// Per-thread index of pending runs, scored by creation time.
    fn pending_index_key(thread: &str) -> String {
        format!("lc:cp:{{{thread}}}:pending_index")
    }

    /// A thread-bound backend only serves its own thread; the threaded trait
    /// methods assert the requested thread matches before delegating.
    fn assert_thread(&self, thread: &str) -> GraphResult<()> {
        if thread != self.thread_id {
            return Err(GraphError::CheckpointError(format!(
                "this checkpointer is scoped to thread '{}', not '{thread}'",
                self.thread_id
            )));
        }
        Ok(())
    }

    /// Shared insert path writing under `thread`; `parent_id` records the
    /// checkpoint this one was forked from (fork lineage).
    ///
    /// An inherent (not trait) helper so the trait impl can call it: it is a
    /// private detail of this backend, not a [`Checkpointer`] member.
    async fn insert_internal(
        &self,
        thread: &str,
        parent_id: Option<&str>,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        let id = Uuid::new_v4().to_string();
        let ts = chrono::Utc::now().timestamp();
        let state_json = serde_json::to_string(state)
            .map_err(|e| GraphError::CheckpointError(format!("serialize error: {e}")))?;

        let thread_id = thread.to_string();
        let parent = parent_id.unwrap_or("");

        let mut conn = self.conn.clone();
        // FA-135: sequence reservation, checkpoint write and index insertion
        // are one atomic server-side operation (see `INSERT_SCRIPT`).
        self.insert_script
            .key(Self::seq_key(thread))
            .key(Self::checkpoint_key(thread, &id))
            .key(Self::index_key(thread))
            .arg(id.clone())
            .arg(state_json)
            .arg(ts)
            .arg(recursion_count as i64)
            .arg(thread_id)
            .arg(parent)
            .invoke_async::<_, i64>(&mut conn)
            .await
            .map_err(redis_err)?;
        Ok(id)
    }

    /// Save a checkpoint under an arbitrary thread (AGENT-07).
    ///
    /// Unlike the trait's thread-bound methods (`save_threaded`, …), this does
    /// **not** check the instance's constructor-supplied thread: one
    /// `RedisCheckpointer` (one connection) can serve any number of threads.
    /// Each thread's keys keep the `{thread}` Cluster hash tag, so per-thread
    /// operations stay single-slot even in Redis Cluster.
    pub async fn save_for_thread(
        &self,
        thread: &str,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        validate_thread(thread)?;
        self.insert_internal(thread, None, state, recursion_count)
            .await
    }

    /// Save a checkpoint under `thread`, stamped as forked from `parent_id`.
    pub async fn save_fork_for_thread(
        &self,
        parent_id: Option<&str>,
        thread: &str,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        validate_thread(thread)?;
        self.insert_internal(thread, parent_id, state, recursion_count)
            .await
    }

    /// Load `checkpoint_id` from `thread`.
    pub async fn load_for_thread(&self, thread: &str, checkpoint_id: &str) -> GraphResult<S> {
        let mut conn = self.conn.clone();
        let state_json: Option<String> = conn
            .hget(Self::checkpoint_key(thread, checkpoint_id), "state")
            .await
            .map_err(redis_err)?;
        let state_json = state_json.ok_or_else(|| {
            GraphError::CheckpointError(format!("Checkpoint '{checkpoint_id}' not found"))
        })?;
        serde_json::from_str(&state_json)
            .map_err(|e| GraphError::CheckpointError(format!("deserialize error: {e}")))
    }

    /// List `thread`'s checkpoint ids, oldest first.
    pub async fn list_for_thread(&self, thread: &str) -> GraphResult<Vec<String>> {
        let mut conn = self.conn.clone();
        conn.zrange(Self::index_key(thread), 0, -1)
            .await
            .map_err(redis_err)
    }

    /// Full snapshots of `thread`, oldest first.
    pub async fn snapshots_for_thread(&self, thread: &str) -> GraphResult<Vec<CheckpointInfo<S>>> {
        let mut conn = self.conn.clone();
        // The zset score is the assigned seq; zrange_withscores yields (id, seq)
        // ordered ascending, matching list_for_thread.
        let scored: Vec<(String, f64)> = conn
            .zrange_withscores(Self::index_key(thread), 0, -1)
            .await
            .map_err(redis_err)?;
        let mut snaps = Vec::with_capacity(scored.len());
        for (id, seq) in scored {
            let key = Self::checkpoint_key(thread, &id);
            let (state_json, ts, recursion_count, parent_id): (String, i64, i64, String) =
                redis::pipe()
                    .hget(&key, "state")
                    .hget(&key, "ts")
                    .hget(&key, "recursion_count")
                    .hget(&key, "parent_id")
                    .query_async(&mut conn)
                    .await
                    .map_err(redis_err)?;
            let state: S = serde_json::from_str(&state_json)
                .map_err(|e| GraphError::CheckpointError(format!("deserialize error: {e}")))?;
            snaps.push(CheckpointInfo {
                id,
                timestamp: ts,
                seq: seq as u64,
                recursion_count: recursion_count as usize,
                state,
                parent: if parent_id.is_empty() {
                    None
                } else {
                    Some(parent_id)
                },
            });
        }
        Ok(snaps)
    }

    /// Delete `checkpoint_id` from `thread`.
    pub async fn delete_for_thread(&self, thread: &str, checkpoint_id: &str) -> GraphResult<()> {
        let mut conn = self.conn.clone();
        redis::pipe()
            .atomic()
            .del(Self::checkpoint_key(thread, checkpoint_id))
            .zrem(Self::index_key(thread), checkpoint_id)
            .query_async::<_, ()>(&mut conn)
            .await
            .map_err(redis_err)?;
        Ok(())
    }

    /// Most recent checkpoint of `thread` by save sequence.
    pub async fn last_for_thread(&self, thread: &str) -> GraphResult<Option<(S, usize)>> {
        let mut conn = self.conn.clone();
        let ids: Vec<String> = conn
            .zrange::<_, Vec<String>>(Self::index_key(thread), -1, -1)
            .await
            .map_err(redis_err)?;
        let Some(id) = ids.into_iter().next() else {
            return Ok(None);
        };
        let key = Self::checkpoint_key(thread, &id);
        let (state_json, recursion_count): (String, i64) = redis::pipe()
            .hget(&key, "state")
            .hget(&key, "recursion_count")
            .query_async(&mut conn)
            .await
            .map_err(redis_err)?;
        let state: S = serde_json::from_str(&state_json)
            .map_err(|e| GraphError::CheckpointError(format!("deserialize error: {e}")))?;
        Ok(Some((state, recursion_count as usize)))
    }

    /// Delete every checkpoint of `thread` and return how many were removed.
    ///
    /// The thread's pending-task record is left untouched; use
    /// [`Checkpointer::clear_pending_task`] for that.
    pub async fn clear_for_thread(&self, thread: &str) -> GraphResult<usize> {
        let mut conn = self.conn.clone();
        // FA-135: the index snapshot and every deletion happen in one Lua
        // invocation, so a concurrent save can no longer land between the read
        // and the transaction and become an unreachable orphan.
        let removed: i64 = self
            .clear_script
            .key(Self::index_key(thread))
            .key(Self::seq_key(thread))
            .arg(Self::checkpoint_prefix(thread))
            .invoke_async(&mut conn)
            .await
            .map_err(redis_err)?;
        Ok(removed as usize)
    }
}

#[async_trait]
impl<S: StateSchema> Checkpointer<S> for RedisCheckpointer<S> {
    async fn save(&self, state: &S, recursion_count: usize) -> GraphResult<String> {
        self.save_for_thread(&self.thread_id, state, recursion_count)
            .await
    }

    async fn save_threaded(
        &self,
        thread: &str,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        // Preserve the historical thread-bound contract of the *threaded trait*
        // API; the new `*_for_thread` inherent methods are the unrestricted
        // per-call entry points (AGENT-07).
        self.assert_thread(thread)?;
        self.save_for_thread(thread, state, recursion_count).await
    }

    async fn save_fork_threaded(
        &self,
        parent_id: Option<&str>,
        thread: &str,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        self.assert_thread(thread)?;
        self.save_fork_for_thread(parent_id, thread, state, recursion_count)
            .await
    }

    async fn load_threaded(&self, thread: &str, checkpoint_id: &str) -> GraphResult<S> {
        self.assert_thread(thread)?;
        self.load_for_thread(thread, checkpoint_id).await
    }

    async fn list_threaded(&self, thread: &str) -> GraphResult<Vec<String>> {
        self.assert_thread(thread)?;
        self.list_for_thread(thread).await
    }

    async fn delete_threaded(&self, thread: &str, checkpoint_id: &str) -> GraphResult<()> {
        self.assert_thread(thread)?;
        self.delete_for_thread(thread, checkpoint_id).await
    }

    async fn last_threaded(&self, thread: &str) -> GraphResult<Option<(S, usize)>> {
        self.assert_thread(thread)?;
        self.last_for_thread(thread).await
    }

    async fn snapshots_threaded(&self, thread: &str) -> GraphResult<Vec<CheckpointInfo<S>>> {
        self.assert_thread(thread)?;
        self.snapshots_for_thread(thread).await
    }

    async fn legacy_thread(&self) -> String {
        self.thread_id.clone()
    }

    async fn save_pending_task(
        &self,
        thread: &str,
        node: &str,
        run_id: &str,
        seq: usize,
    ) -> GraphResult<()> {
        validate_thread(thread)?;
        let mut conn = self.conn.clone();
        let now = chrono::Utc::now();
        let key = Self::pending_key(thread, run_id);
        let index = Self::pending_index_key(thread);
        redis::pipe()
            .atomic()
            .hset(&key, "thread_id", thread)
            .hset(&key, "node", node)
            .hset(&key, "run_id", run_id)
            .hset(&key, "seq", seq as i64)
            .hset(&key, "created_at", now.timestamp())
            .zadd(&index, run_id, now.timestamp_millis())
            .query_async::<_, ()>(&mut conn)
            .await
            .map_err(redis_err)?;
        Ok(())
    }

    async fn clear_pending_task(&self, thread: &str, run_id: &str) -> GraphResult<()> {
        // FA-96: clear only this run's record; a concurrent run keeps its own.
        let mut conn = self.conn.clone();
        let key = Self::pending_key(thread, run_id);
        let index = Self::pending_index_key(thread);
        redis::pipe()
            .atomic()
            .del(&key)
            .zrem(&index, run_id)
            .query_async::<_, ()>(&mut conn)
            .await
            .map_err(redis_err)?;
        Ok(())
    }

    async fn pending_task(&self, thread: &str) -> GraphResult<Option<PendingTask>> {
        let mut conn = self.conn.clone();
        let index = Self::pending_index_key(thread);
        let prefix = Self::pending_prefix(thread);
        let fields: Option<Vec<Option<String>>> = redis::Script::new(PENDING_READ_SCRIPT)
            .key(&index)
            .arg(&prefix)
            .invoke_async(&mut conn)
            .await
            .map_err(redis_err)?;
        let Some(fields) = fields else {
            return Ok(None);
        };
        if fields.len() != 5 {
            return Ok(None);
        }
        let thread_id = fields[0].clone();
        let node = fields[1].clone();
        let run_id = fields[2].clone();
        let seq = fields[3]
            .as_deref()
            .and_then(|value| value.parse::<i64>().ok());
        let created_at = fields[4]
            .as_deref()
            .and_then(|value| value.parse::<i64>().ok());
        match (thread_id, node, run_id, seq, created_at) {
            (Some(thread), Some(node), Some(run_id), Some(seq), Some(created_at)) => {
                Ok(Some(PendingTask {
                    thread,
                    node,
                    run_id,
                    seq: seq as usize,
                    created_at,
                }))
            }
            _ => Ok(None),
        }
    }

    async fn load(&self, checkpoint_id: &str) -> GraphResult<S> {
        self.load_for_thread(&self.thread_id, checkpoint_id).await
    }

    async fn list(&self) -> GraphResult<Vec<String>> {
        self.list_for_thread(&self.thread_id).await
    }

    async fn snapshots(&self) -> GraphResult<Vec<CheckpointInfo<S>>> {
        self.snapshots_for_thread(&self.thread_id).await
    }

    async fn delete(&self, checkpoint_id: &str) -> GraphResult<()> {
        self.delete_for_thread(&self.thread_id, checkpoint_id).await
    }

    async fn last(&self) -> GraphResult<Option<(S, usize)>> {
        self.last_for_thread(&self.thread_id).await
    }

    async fn update_state(
        &self,
        checkpoint_id: &str,
        state: &S,
        expected_version: u64,
    ) -> GraphResult<u64> {
        let state_json = serde_json::to_string(state)
            .map_err(|e| GraphError::CheckpointError(format!("serialize error: {e}")))?;
        let mut conn = self.conn.clone();
        let (status, value): (i64, i64) = self
            .update_script
            .key(Self::checkpoint_key(&self.thread_id, checkpoint_id))
            .arg(expected_version as i64)
            .arg(state_json)
            .invoke_async(&mut conn)
            .await
            .map_err(redis_err)?;
        match status {
            1 => Ok(value as u64),
            0 => Err(GraphError::CheckpointVersionConflict {
                checkpoint_id: checkpoint_id.to_string(),
                expected: expected_version,
                actual: value as u64,
            }),
            _ => Err(GraphError::CheckpointError(format!(
                "Checkpoint '{checkpoint_id}' not found"
            ))),
        }
    }
}

fn redis_err(e: redis::RedisError) -> GraphError {
    GraphError::CheckpointError(format!("redis error: {e}"))
}

/// Reject an empty per-call thread id (the constructor already rejects it for
/// the bound thread; the `*_for_thread` methods need the same guard).
fn validate_thread(thread: &str) -> GraphResult<()> {
    if thread.is_empty() {
        return Err(GraphError::CheckpointError(
            "thread_id must not be empty".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Live-server tests, ignored by default. Run with a reachable Redis:
    //!
    //! ```text
    //! LANGCHAINRUST_TEST_REDIS_URL=redis://127.0.0.1:6379/ \
    //! cargo test -p lc-langgraph --features checkpoint-redis -- --ignored
    //! ```

    use super::*;
    use crate::state::AgentState;

    /// FA-135: the prefix the clear script concatenates with each indexed id
    /// must be exactly the checkpoint-key prefix, or the Lua deletions target
    /// non-existent keys and leave every hash orphaned.
    #[test]
    fn clear_prefix_matches_checkpoint_key_layout() {
        let thread = "thread-1";
        assert_eq!(
            format!(
                "{}{}",
                RedisCheckpointer::<AgentState>::checkpoint_prefix(thread),
                "abc"
            ),
            RedisCheckpointer::<AgentState>::checkpoint_key(thread, "abc")
        );
    }

    async fn test_client(thread: &str) -> Option<RedisCheckpointer<AgentState>> {
        let Ok(url) = std::env::var("LANGCHAINRUST_TEST_REDIS_URL") else {
            return None;
        };
        // Unique thread per run: also gives a fresh Redis Cluster hash tag.
        let thread = format!("{thread}-{}", Uuid::new_v4());
        Some(
            RedisCheckpointer::<AgentState>::connect(&url, thread)
                .await
                .expect("connect"),
        )
    }

    #[tokio::test]
    #[ignore = "requires LANGCHAINRUST_TEST_REDIS_URL"]
    async fn redis_roundtrip_and_ordering() {
        let Some(cp) = test_client("rt").await else {
            return;
        };
        assert!(cp.list().await.unwrap().is_empty());
        let id1 = cp.save(&AgentState::new("one"), 1).await.unwrap();
        let id2 = cp.save(&AgentState::new("two"), 2).await.unwrap();
        assert_eq!(cp.load(&id1).await.unwrap().input, "one");
        assert_eq!(cp.list().await.unwrap(), vec![id1.clone(), id2.clone()]);
        let (last, recursion) = cp.last().await.unwrap().unwrap();
        assert_eq!(last.input, "two");
        assert_eq!(recursion, 2);
        cp.delete(&id1).await.unwrap();
        assert_eq!(cp.list().await.unwrap(), vec![id2]);
        assert!(cp.load(&id1).await.is_err());
    }

    #[tokio::test]
    #[ignore = "requires LANGCHAINRUST_TEST_REDIS_URL"]
    async fn redis_update_state_occ() {
        let Some(cp) = test_client("occ").await else {
            return;
        };
        let id = cp.save(&AgentState::new("v1"), 0).await.unwrap();
        assert_eq!(
            cp.update_state(&id, &AgentState::new("v2"), 1)
                .await
                .unwrap(),
            2
        );
        let err = cp
            .update_state(&id, &AgentState::new("stale"), 1)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            GraphError::CheckpointVersionConflict {
                expected: 1,
                actual: 2,
                ..
            }
        ));
        assert!(cp
            .update_state("missing", &AgentState::new("x"), 1)
            .await
            .is_err());
    }
}
