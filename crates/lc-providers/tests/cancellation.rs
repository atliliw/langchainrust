//! CORE-05: provider SSE reads must observe `RunnableConfig::cancellation_token`.
//!
//! The provider streaming path spawns a task that reads the HTTP response. Before
//! CORE-05 that task only stopped when the peer closed the connection, so a
//! cancelled caller left the request (and its socket) draining in the background.
//! The read loop now races `byte_stream.next()` against `token.cancelled()`;
//! cancelling returns from the task, drops the response, and closes the socket.
//!
//! The stub server below emits exactly one SSE event and then holds the
//! connection open until the client closes it, which is the case a
//! cancellation-blind reader would hang on forever.

use std::time::Duration;

use futures_util::StreamExt;
use lc_core::language_models::BaseChatModel;
use lc_core::runnables::{CancellationToken, RunnableConfig};
use lc_providers::{OpenAIChat, OpenAIConfig};
use lc_schema::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// One OpenAI-compatible text delta; no `[DONE]`, no `finish_reason` and no
/// usage — the server deliberately never terminates the stream.
const FIRST_EVENT: &str = "data: {\"id\":\"chatcmpl-cancel\",\"object\":\"chat.completion.chunk\",\
\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\
\"delta\":{\"content\":\"first\"},\"finish_reason\":null}]}\n\n";

#[tokio::test]
async fn openai_stream_ends_within_one_second_of_cancellation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    // `server_saw_close` fires when the client drops the connection (read → 0).
    let (close_tx, close_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        // Consume the request head/body (we do not care about its content).
        let mut buf = [0u8; 8192];
        let _ = socket.read(&mut buf).await;

        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\n\
                  Content-Type: text/event-stream\r\n\
                  Transfer-Encoding: chunked\r\n\
                  Connection: keep-alive\r\n\r\n",
            )
            .await
            .unwrap();
        // One HTTP chunk carrying one complete SSE event.
        let framed = format!("{:x}\r\n{}\r\n", FIRST_EVENT.len(), FIRST_EVENT);
        socket.write_all(framed.as_bytes()).await.unwrap();
        socket.flush().await.unwrap();

        // Hold the response open. A cancellation-blind reader parks here.
        loop {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => {
                    let _ = close_tx.send(());
                    break;
                }
                Ok(_) => {}
            }
        }
    });

    let chat = OpenAIChat::new(
        OpenAIConfig::new("sk-test")
            .with_base_url(format!("http://{addr}/v1"))
            .with_model("gpt-4o"),
    );
    let token = CancellationToken::new();
    let config = RunnableConfig::new().with_cancellation_token(token.clone());

    let mut stream = chat
        .stream_chat(vec![Message::human("hello")], Some(config))
        .await
        .expect("stream establishment succeeds");

    // Prove the stream is live before cancelling.
    let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("first chunk within 2s")
        .expect("stream yields an item")
        .expect("first event parses");
    assert_eq!(first.text, "first");

    token.cancel();

    // The read task must abort promptly, closing the consumer channel.
    let ended = tokio::time::timeout(Duration::from_secs(1), stream.next()).await;
    match ended {
        Ok(None) => {}
        Ok(Some(item)) => panic!("expected the stream to end, got {item:?}"),
        Err(_) => panic!("stream did not end within 1s of cancellation"),
    }

    // And the socket must actually be closed, not merely abandoned: the stub
    // server observes EOF.
    tokio::time::timeout(Duration::from_secs(2), close_rx)
        .await
        .expect("provider connection stays open after cancellation")
        .expect("stub server reports client close");
}
