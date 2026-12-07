// lc-tools/src/browser/proxy.rs
//! Loopback resolving proxy for a Chrome launched by [`super::ChromeLauncher`].
//!
//! Chrome's own resolver connects to whatever address DNS returns at connect
//! time, so the CDP `Fetch.requestPaused` check cannot pin the address it
//! finally uses (FA-153). When the browser is launched by this crate, Chrome is
//! forced through this proxy instead: every target host is resolved here,
//! rejected when it maps to a private address (unless opted in), pinned to the
//! address set observed on first use, and connected to by IP. TLS still runs
//! end-to-end through the tunnel, so SNI, certificates and virtual hosting are
//! unchanged.
//!
//! The proxy speaks the subset Chrome uses:
//! - `CONNECT host:port` for HTTPS/WSS tunnels;
//! - absolute-form `GET http://host/path` for plain HTTP/WS, rewritten to
//!   origin-form before forwarding.
//!
//! It is bound to `127.0.0.1` on an ephemeral port and lives only as long as
//! the [`super::ChromeSession`].

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use lc_core::tools::ToolError;

/// Upper bound on a proxied request head; anything larger is malformed.
const MAX_HEAD_BYTES: usize = 64 * 1024;
/// Bound on reading the request head.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Bound on resolving and connecting to the target.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// First-use address set per host. A later resolution that differs is a
/// DNS-rebinding signal and is rejected.
type Pins = Mutex<HashMap<String, Vec<IpAddr>>>;

/// A loopback HTTP proxy that resolves, validates and pins every target.
pub(super) struct ResolvingProxy {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

impl ResolvingProxy {
    /// Binds an ephemeral loopback port and starts accepting connections.
    pub(super) async fn start(allow_private: bool) -> Result<Self, ToolError> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .map_err(|e| ToolError::ExecutionFailed(format!("browser proxy bind failed: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| ToolError::ExecutionFailed(format!("browser proxy address: {e}")))?;
        let (shutdown, mut stopped) = oneshot::channel();
        let pins: Arc<Pins> = Arc::new(Mutex::new(HashMap::new()));
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stopped => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _peer)) = accepted else { break };
                        let pins = Arc::clone(&pins);
                        tokio::spawn(async move {
                            proxy_connection(stream, allow_private, pins).await;
                        });
                    }
                }
            }
        });
        Ok(Self {
            addr,
            shutdown: Some(shutdown),
        })
    }

    /// Loopback port Chrome should use as its `--proxy-server`.
    pub(super) fn port(&self) -> u16 {
        self.addr.port()
    }
}

impl Drop for ResolvingProxy {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

/// Why a proxied request could not be served.
enum ProxyFailure {
    /// The target is forbidden by the SSRF policy (answered with 403).
    Blocked(String),
    /// Resolution/connect/parse failed (answered with 502).
    Upstream(String),
}

async fn proxy_connection(mut client: TcpStream, allow_private: bool, pins: Arc<Pins>) {
    let head = match tokio::time::timeout(HANDSHAKE_TIMEOUT, read_head(&mut client)).await {
        Ok(Ok(Some(head))) => head,
        Ok(Ok(None)) => return,
        Ok(Err(failure)) => {
            respond_error(&mut client, &failure).await;
            return;
        }
        Err(_) => {
            respond_error(
                &mut client,
                &ProxyFailure::Upstream("timed out reading the proxy request".to_string()),
            )
            .await;
            return;
        }
    };
    let (head_end, request_line_end) = match head_offsets(&head) {
        Some(offsets) => offsets,
        None => {
            respond_error(
                &mut client,
                &ProxyFailure::Upstream("malformed proxy request head".to_string()),
            )
            .await;
            return;
        }
    };

    let request_line = String::from_utf8_lossy(&head[..request_line_end]);
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        respond_error(
            &mut client,
            &ProxyFailure::Upstream("malformed proxy request line".to_string()),
        )
        .await;
        return;
    };

    if method.eq_ignore_ascii_case("CONNECT") {
        tunnel(client, target, allow_private, &pins, &head[head_end..]).await;
    } else {
        // `head_end - 2` drops the blank-line terminator; the forwarding path
        // emits exactly one CRLFCRLF after the filtered headers.
        forward_http(
            client,
            method,
            target,
            version,
            &head[request_line_end + 2..head_end - 2],
            allow_private,
            &pins,
            &head[head_end..],
        )
        .await;
    }
}

/// Serves a `CONNECT host:port` tunnel.
async fn tunnel(
    mut client: TcpStream,
    target: &str,
    allow_private: bool,
    pins: &Pins,
    early_body: &[u8],
) {
    let (host, port) = match split_authority(target, 443) {
        Ok(parsed) => parsed,
        Err(failure) => {
            respond_error(&mut client, &failure).await;
            return;
        }
    };
    let ip = match resolve_target(&host, port, allow_private, pins).await {
        Ok(ip) => ip,
        Err(failure) => {
            respond_error(&mut client, &failure).await;
            return;
        }
    };
    let mut upstream = match connect_ip(ip, port).await {
        Ok(stream) => stream,
        Err(failure) => {
            respond_error(&mut client, &failure).await;
            return;
        }
    };
    if client
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .await
        .is_err()
    {
        return;
    }
    if !early_body.is_empty() && upstream.write_all(early_body).await.is_err() {
        return;
    }
    let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
}

/// Forwards an absolute-form plain-HTTP request as origin-form.
#[allow(clippy::too_many_arguments)]
async fn forward_http(
    mut client: TcpStream,
    method: &str,
    target: &str,
    version: &str,
    headers: &[u8],
    allow_private: bool,
    pins: &Pins,
    early_body: &[u8],
) {
    let url = match url::Url::parse(target) {
        Ok(url) if url.scheme() == "http" => url,
        _ => {
            respond_error(
                &mut client,
                &ProxyFailure::Upstream(format!("unsupported proxy target: {target}")),
            )
            .await;
            return;
        }
    };
    let Some(host) = url.host_str() else {
        respond_error(
            &mut client,
            &ProxyFailure::Upstream(format!("proxy target has no host: {target}")),
        )
        .await;
        return;
    };
    let port = url.port_or_known_default().unwrap_or(80);
    let ip = match resolve_target(host, port, allow_private, pins).await {
        Ok(ip) => ip,
        Err(failure) => {
            respond_error(&mut client, &failure).await;
            return;
        }
    };
    let mut upstream = match connect_ip(ip, port).await {
        Ok(stream) => stream,
        Err(failure) => {
            respond_error(&mut client, &failure).await;
            return;
        }
    };

    let mut forwarded = Vec::with_capacity(headers.len() + early_body.len() + 32);
    let path = format!(
        "{}{}",
        url.path(),
        url.query().map(|q| format!("?{q}")).unwrap_or_default()
    );
    forwarded.extend_from_slice(format!("{method} {path} {version}\r\n").as_bytes());
    // One proxy connection serves one plain-HTTP request: Chrome may otherwise
    // reuse it for a second absolute-form request that would be relayed to the
    // first origin. `Connection: close` makes Chrome open a fresh connection
    // (and a fresh policy decision) per request. WebSocket upgrades are the
    // exception: their `Connection: Upgrade` header is the tunnel itself.
    let upgrades = has_header(headers, b"upgrade");
    append_origin_headers(&mut forwarded, headers, !upgrades);
    if !upgrades {
        forwarded.extend_from_slice(b"Connection: close\r\n");
    }
    forwarded.extend_from_slice(b"\r\n");
    forwarded.extend_from_slice(early_body);

    if upstream.write_all(&forwarded).await.is_err() {
        return;
    }
    let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
}

/// Keeps the original header bytes (including their casing) while dropping
/// proxy-only hop headers. `strip_connection` is set for ordinary requests
/// (the caller then adds `Connection: close`); WebSocket upgrades keep theirs.
fn append_origin_headers(forwarded: &mut Vec<u8>, headers: &[u8], strip_connection: bool) {
    let mut rest = headers;
    while !rest.is_empty() {
        let end = find_crlf(rest).unwrap_or(rest.len());
        let line = &rest[..end];
        if !(is_proxy_header(line) || strip_connection && has_header_name(line, b"connection")) {
            forwarded.extend_from_slice(line);
            forwarded.extend_from_slice(b"\r\n");
        }
        rest = if end + 2 <= rest.len() {
            &rest[end + 2..]
        } else {
            &[]
        };
    }
}

fn has_header(headers: &[u8], name: &[u8]) -> bool {
    let mut rest = headers;
    while !rest.is_empty() {
        let end = find_crlf(rest).unwrap_or(rest.len());
        if has_header_name(&rest[..end], name) {
            return true;
        }
        rest = if end + 2 <= rest.len() {
            &rest[end + 2..]
        } else {
            &[]
        };
    }
    false
}

fn has_header_name(line: &[u8], name: &[u8]) -> bool {
    let name_end = line.iter().position(|&b| b == b':').unwrap_or(line.len());
    line[..name_end].eq_ignore_ascii_case(name)
}

fn is_proxy_header(line: &[u8]) -> bool {
    has_header_name(line, b"proxy-connection") || has_header_name(line, b"proxy-authorization")
}

/// Reads a proxy request head, stopping at the blank line. Any body bytes that
/// arrived in the same read are returned as part of the buffer; callers split
/// them at [`head_offsets`].
async fn read_head(client: &mut TcpStream) -> Result<Option<Vec<u8>>, ProxyFailure> {
    let mut buffer = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    loop {
        let read = client.read(&mut chunk).await.map_err(|e| {
            ProxyFailure::Upstream(format!("failed to read the proxy request: {e}"))
        })?;
        if read == 0 {
            return Ok(if buffer.is_empty() {
                None
            } else {
                Some(buffer)
            });
        }
        buffer.extend_from_slice(&chunk[..read]);
        if find_double_crlf(&buffer).is_some() {
            return Ok(Some(buffer));
        }
        if buffer.len() > MAX_HEAD_BYTES {
            return Err(ProxyFailure::Upstream(
                "proxy request head exceeds the size limit".to_string(),
            ));
        }
    }
}

/// Returns `(end of the head including CRLFCRLF, end of the request line)`.
fn head_offsets(head: &[u8]) -> Option<(usize, usize)> {
    let head_end = find_double_crlf(head)? + 4;
    let request_line_end = find_crlf(head)?;
    (request_line_end < head_end).then_some((head_end, request_line_end))
}

fn find_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(2).position(|window| window == b"\r\n")
}

fn find_double_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

/// Splits `host:port` (including bracketed IPv6) and applies the scheme default.
fn split_authority(authority: &str, default_port: u16) -> Result<(String, u16), ProxyFailure> {
    let malformed = || ProxyFailure::Upstream(format!("malformed proxy authority: {authority}"));
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, tail) = rest.split_once(']').ok_or_else(malformed)?;
        let port = match tail.strip_prefix(':') {
            Some(port) => port.parse().map_err(|_| malformed())?,
            None if tail.is_empty() => default_port,
            None => return Err(malformed()),
        };
        return Ok((host.to_string(), port));
    }
    match authority.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && !port.is_empty() => {
            let port = port.parse().map_err(|_| malformed())?;
            Ok((host.to_string(), port))
        }
        Some(_) => Err(malformed()),
        None => Ok((authority.to_string(), default_port)),
    }
}

/// Resolves a target, enforces the private-address policy, and pins its address
/// set. The returned address is always one from the pinned set.
async fn resolve_target(
    host: &str,
    port: u16,
    allow_private: bool,
    pins: &Pins,
) -> Result<IpAddr, ProxyFailure> {
    let host_key = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if host_key.is_empty() {
        return Err(ProxyFailure::Upstream(
            "proxy target host is empty".to_string(),
        ));
    }

    let mut addresses: Vec<IpAddr> = if let Ok(literal) = host_key.parse::<IpAddr>() {
        vec![literal]
    } else {
        let resolved = tokio::time::timeout(
            CONNECT_TIMEOUT,
            tokio::net::lookup_host((host_key.as_str(), port)),
        )
        .await
        .map_err(|_| ProxyFailure::Upstream(format!("timed out resolving {host_key}")))?
        .map_err(|e| ProxyFailure::Upstream(format!("failed to resolve {host_key}: {e}")))?;
        resolved.map(|socket| socket.ip()).collect()
    };
    addresses.sort();
    addresses.dedup();
    if addresses.is_empty() {
        return Err(ProxyFailure::Upstream(format!(
            "no addresses for {host_key}"
        )));
    }

    if !allow_private {
        if let Some(private) = addresses
            .iter()
            .find(|address| lc_core::ssrf::is_private_ip(address))
        {
            return Err(ProxyFailure::Blocked(format!(
                "{host_key} resolves to private address {private}"
            )));
        }
    }

    let mut pins = match pins.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(pinned) = pins.get(&host_key).cloned() {
        if pinned != addresses {
            return Err(ProxyFailure::Blocked(format!(
                "{host_key} changed address set during the session (possible DNS rebinding)"
            )));
        }
        return preferred(&pinned)
            .ok_or_else(|| ProxyFailure::Upstream(format!("no usable address for {host_key}")));
    }
    pins.insert(host_key.clone(), addresses.clone());
    preferred(&addresses)
        .ok_or_else(|| ProxyFailure::Upstream(format!("no usable address for {host_key}")))
}

/// Prefers IPv4 so a host with both families uses the more commonly reachable
/// path; Chrome would normally race both, but the proxy has a single pinned
/// address per connection.
fn preferred(addresses: &[IpAddr]) -> Option<IpAddr> {
    addresses
        .iter()
        .copied()
        .find(IpAddr::is_ipv4)
        .or_else(|| addresses.first().copied())
}

async fn connect_ip(ip: IpAddr, port: u16) -> Result<TcpStream, ProxyFailure> {
    match tokio::time::timeout(
        CONNECT_TIMEOUT,
        TcpStream::connect(SocketAddr::new(ip, port)),
    )
    .await
    {
        Ok(Ok(stream)) => Ok(stream),
        Ok(Err(e)) => Err(ProxyFailure::Upstream(format!(
            "failed to connect to {ip}:{port}: {e}"
        ))),
        Err(_) => Err(ProxyFailure::Upstream(format!(
            "timed out connecting to {ip}:{port}"
        ))),
    }
}

async fn respond_error(client: &mut TcpStream, failure: &ProxyFailure) {
    let (status, reason, detail) = match failure {
        ProxyFailure::Blocked(detail) => (403, "Forbidden", detail.as_str()),
        ProxyFailure::Upstream(detail) => (502, "Bad Gateway", detail.as_str()),
    };
    let body = format!("{detail}\n");
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = client.write_all(response.as_bytes()).await;
    let _ = client.shutdown().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn read_until_closed(stream: &mut TcpStream) -> Vec<u8> {
        let mut response = Vec::new();
        let _ =
            tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response)).await;
        response
    }

    #[tokio::test]
    async fn absolute_form_request_is_forwarded_in_origin_form() {
        let origin = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let origin_addr = origin.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_by_server = Arc::clone(&seen);
        tokio::spawn(async move {
            let (mut socket, _) = origin.accept().await.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let read = socket.read(&mut chunk).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
            }
            *seen_by_server.lock().unwrap() = String::from_utf8_lossy(&request).into_owned();
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });

        let proxy = ResolvingProxy::start(true).await.unwrap();
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, proxy.port()))
            .await
            .unwrap();
        let request = format!(
            "GET http://127.0.0.1:{}/hello?x=1 HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\
             Proxy-Connection: keep-alive\r\n\r\n",
            origin_addr.port(),
            origin_addr.port()
        );
        client.write_all(request.as_bytes()).await.unwrap();
        let response = read_until_closed(&mut client).await;

        assert!(
            String::from_utf8_lossy(&response).contains("200 OK"),
            "response: {}",
            String::from_utf8_lossy(&response)
        );
        let forwarded = seen.lock().unwrap().clone();
        assert!(
            forwarded.starts_with("GET /hello?x=1 HTTP/1.1\r\n"),
            "forwarded head: {forwarded:?}"
        );
        assert!(
            !forwarded.to_ascii_lowercase().contains("proxy-connection"),
            "proxy-only header leaked to the origin: {forwarded:?}"
        );
    }

    #[tokio::test]
    async fn private_target_is_blocked_when_not_opted_in() {
        let proxy = ResolvingProxy::start(false).await.unwrap();
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, proxy.port()))
            .await
            .unwrap();
        client
            .write_all(b"GET http://127.0.0.1:9/secret HTTP/1.1\r\nHost: 127.0.0.1:9\r\n\r\n")
            .await
            .unwrap();
        let response = read_until_closed(&mut client).await;
        assert!(
            String::from_utf8_lossy(&response).contains("403 Forbidden"),
            "response: {}",
            String::from_utf8_lossy(&response)
        );
    }

    #[tokio::test]
    async fn connect_tunnel_relays_bytes() {
        let origin = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let origin_addr = origin.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = origin.accept().await.unwrap();
            let mut request = [0u8; 4];
            socket.read_exact(&mut request).await.unwrap();
            socket.write_all(b"pong").await.unwrap();
        });

        let proxy = ResolvingProxy::start(true).await.unwrap();
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, proxy.port()))
            .await
            .unwrap();
        let request = format!(
            "CONNECT 127.0.0.1:{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
            origin_addr.port(),
            origin_addr.port()
        );
        client.write_all(request.as_bytes()).await.unwrap();

        let mut reply = [0u8; 39];
        client.read_exact(&mut reply).await.unwrap();
        assert!(String::from_utf8_lossy(&reply).starts_with("HTTP/1.1 200"));
        client.write_all(b"ping").await.unwrap();
        let mut echoed = [0u8; 4];
        client.read_exact(&mut echoed).await.unwrap();
        assert_eq!(&echoed, b"pong");
    }
}
