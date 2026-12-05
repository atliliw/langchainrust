use async_trait::async_trait;
use futures_util::Stream;
use lc_core::{
    language_models::{BaseLanguageModel, LLMResult, StreamChunk},
    runnables::{Runnable, RunnableConfig},
    BaseChatModel,
};
use lc_schema::Message;
use lc_sessions::EventStore;
use lc_sessions::{
    EventSessionManager, FileCheckpoint, FileEventStore, MemoryEventStore, SessionCheckpoint,
};
use std::{pin::Pin, sync::Arc, time::Duration};
use tokio::sync::Semaphore;
struct BlockingLlm {
    started: Arc<Semaphore>,
    resume: Arc<Semaphore>,
}
impl BaseLanguageModel<Vec<Message>, LLMResult> for BlockingLlm {
    fn model_name(&self) -> &str {
        "mock"
    }
    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }
    fn with_temperature(self, _: f32) -> Self {
        self
    }
    fn with_max_tokens(self, _: usize) -> Self {
        self
    }
}
#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for BlockingLlm {
    type Error = std::io::Error;
    async fn invoke(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.started.add_permits(1);
        self.resume.acquire().await.unwrap().forget();
        Ok(LLMResult {
            content: "reply".into(),
            model: "mock".into(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}
#[async_trait]
impl BaseChatModel for BlockingLlm {
    async fn chat(
        &self,
        m: Vec<Message>,
        c: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.invoke(m, c).await
    }
    async fn stream_chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        unimplemented!()
    }
}
#[tokio::test]
async fn deletion_waits_for_chat_across_file_store_instances() {
    let root = std::env::temp_dir().join(format!("lc-v034-{}", uuid::Uuid::new_v4()));
    let a = Arc::new(EventSessionManager::new(Arc::new(FileEventStore::new(
        root.clone(),
    ))));
    let b = Arc::new(EventSessionManager::new(Arc::new(FileEventStore::new(
        root.clone(),
    ))));
    let id = a.create_session().await.unwrap();
    let started = Arc::new(Semaphore::new(0));
    let resume = Arc::new(Semaphore::new(0));
    let chat = {
        let b = b.clone();
        let id = id.clone();
        let llm = BlockingLlm {
            started: started.clone(),
            resume: resume.clone(),
        };
        tokio::spawn(async move { b.chat(&id, &llm, "hello".into()).await })
    };
    started.acquire().await.unwrap().forget();
    let mut deletion = {
        let a = a.clone();
        let id = id.clone();
        tokio::spawn(async move { a.delete_session(&id).await })
    };
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut deletion)
            .await
            .is_err()
    );
    resume.add_permits(1);
    chat.await.unwrap().unwrap();
    deletion.await.unwrap().unwrap();
    assert!(b.history(&id).await.is_err());
    assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
    std::fs::remove_dir_all(root).unwrap();
}
#[tokio::test]
async fn deletion_removes_checkpoints_for_every_branch() {
    let root = std::env::temp_dir().join(format!("lc-v034-cp-{}", uuid::Uuid::new_v4()));
    let cp = Arc::new(FileCheckpoint::new(root.clone()));
    let main =
        EventSessionManager::new(Arc::new(MemoryEventStore::new())).with_checkpoint(cp.clone());
    let id = main.create_session().await.unwrap();
    let fork = main.fork_session(&id, "fork", None).await.unwrap();
    fork.save_checkpoint(&id).await.unwrap();
    main.delete_session(&id).await.unwrap();
    assert!(cp.latest(&id, "fork").await.unwrap().is_none());
    assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn deletion_removes_orphaned_temp_files_only_for_the_target_session() {
    let root = std::env::temp_dir().join(format!("lc-v034-cp-tmp-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let cp = FileCheckpoint::new(root.clone());
    let temp = |session: &str| {
        let path = cp.path_for(session, "fork.json.tmp-other");
        let mut name = path.file_name().unwrap().to_os_string();
        name.push(".tmp-123-0");
        root.join(name)
    };
    let target = temp("session");
    let other = temp("other");
    std::fs::write(&target, "private").unwrap();
    std::fs::write(&other, "other").unwrap();
    cp.remove_session("session").await.unwrap();
    assert!(!target.exists());
    assert!(other.exists());
    assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_cleanup_waits_for_session_writer() {
    use fs4::FileExt;
    let root = std::env::temp_dir().join(format!("lc-v034-cp-lock-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let cp = Arc::new(FileCheckpoint::new(root.clone()));
    let path = cp.path_for("session", "main");
    let name = path.file_name().unwrap().to_string_lossy();
    let (prefix, _) = name.split_once("__").unwrap();
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(format!("{prefix}__.lock")))
        .unwrap();
    FileExt::try_lock(&lock).unwrap();
    let cp2 = cp.clone();
    let mut removal = tokio::spawn(async move { cp2.remove_session("session").await });
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut removal)
            .await
            .is_err()
    );
    FileExt::unlock(&lock).unwrap();
    removal.await.unwrap().unwrap();
    drop(lock);
    assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn child_file_session_lock() {
    let Some(root) = std::env::var_os("LC_V034_LOCK_CHILD") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    std::fs::write(root.join("child-ready"), b"ready").unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let store = FileEventStore::new(root);
        let _guard = store.lock_session_operation("same-session").await.unwrap();
    });
}

#[tokio::test]
async fn file_session_lock_is_shared_across_processes() {
    let root = std::env::temp_dir().join(format!("lc-v034-process-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let store = FileEventStore::new(root.clone());
    let guard = store.lock_session_operation("same-session").await.unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_file_session_lock", "--nocapture"])
        .env("LC_V034_LOCK_CHILD", &root)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !root.join("child-ready").exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let blocked = child.try_wait().unwrap().is_none();
    drop(guard);
    let status = child.wait().unwrap();
    assert!(root.is_absolute() && root.starts_with(std::env::temp_dir()));
    std::fs::remove_dir_all(root).unwrap();
    assert!(blocked && status.success());
}
