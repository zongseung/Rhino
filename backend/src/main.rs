//! Local OpenAI-compatible gateway. No EXO, Python or Metal runtime required.
#[allow(dead_code)]
#[path = "../../token-budget/vendor/codex/truncate.rs"]
mod codex_truncate;
#[path = "../../token-budget/src/common.rs"]
mod common;
mod policy;
#[path = "../../token-budget/src/search.rs"]
mod search;

use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    BoxError, Json, Router,
};
use futures_util::{stream::poll_fn, Stream, StreamExt};
use serde_json::{json, Value};
use std::{
    env,
    error::Error,
    iter::successors,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokenizers::Tokenizer;
use tokio::sync::{
    mpsc::{self, error::SendTimeoutError},
    OwnedSemaphorePermit, Semaphore,
};

const CLIENT_STALL: Duration = Duration::from_secs(60);

#[derive(Clone)]
struct App {
    origin: String,
    http: reqwest::Client,
    tokenizer: Arc<Tokenizer>,
    slot: Arc<Semaphore>,
    cache: Arc<Mutex<policy::Cache>>,
}

fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"type":"gateway_error"}})),
    )
        .into_response()
}

// Display only: Debug output can include the EXO address.
fn log(message: &str, cause: &(dyn Error + 'static)) {
    let chain: String = successors(Some(cause), |&e| e.source())
        .map(|e| format!(": {e}"))
        .collect();
    eprintln!("{message}{chain}");
}

async fn forward(req: reqwest::RequestBuilder, permit: Option<OwnedSemaphorePermit>) -> Response {
    let res = match req.send().await {
        Ok(res) => res,
        Err(e) => {
            // A connect timeout is both, so check the connection first.
            let (status, message) = if e.is_connect() {
                (StatusCode::BAD_GATEWAY, "Cannot connect to EXO")
            } else if e.is_timeout() {
                (StatusCode::GATEWAY_TIMEOUT, "EXO timed out")
            } else {
                (StatusCode::BAD_GATEWAY, "EXO reply was cut off or invalid")
            };
            log(message, &e.without_url());
            return error(status, message);
        }
    };
    let status = res.status();
    let headers = res.headers().clone();
    let stream = res.bytes_stream().map(|chunk| {
        // The status is already sent, so only the log can name this cause.
        chunk.map_err(|e| {
            let e = e.without_url();
            log("EXO reply was cut off", &e);
            e.into()
        })
    });
    let mut out = (status, relay(stream, permit)).into_response();
    for key in [
        header::CONTENT_TYPE,
        header::CACHE_CONTROL,
        header::RETRY_AFTER,
    ] {
        if let Some(value) = headers.get(&key) {
            out.headers_mut().insert(key, value.clone());
        }
    }
    out
}

// Reads EXO in its own task: a client that keeps the connection open but stops
// reading never polls the body, so the body cannot be what releases the slot.
fn relay(
    mut stream: impl Stream<Item = Result<Bytes, BoxError>> + Send + Unpin + 'static,
    permit: Option<OwnedSemaphorePermit>,
) -> Body {
    let (tx, mut rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _slot = permit;
        // Room kept for the error, so a cancelled reply never looks complete.
        let Ok(last) = tx.clone().reserve_owned().await else {
            return;
        };
        loop {
            let chunk = tokio::select! {
                // The client left, possibly before the first byte.
                _ = tx.closed() => return,
                chunk = stream.next() => match chunk {
                    Some(chunk) => chunk,
                    None => return,
                },
            };
            match tx.send_timeout(chunk, CLIENT_STALL).await {
                Ok(()) => {}
                Err(SendTimeoutError::Closed(_)) => return,
                Err(SendTimeoutError::Timeout(_)) => {
                    let message = "The client stopped reading; request cancelled";
                    eprintln!("{message}");
                    last.send(Err(message.into()));
                    return;
                }
            }
        }
    });
    Body::from_stream(poll_fn(move |cx| rx.poll_recv(cx)))
}

async fn models(State(app): State<App>) -> Response {
    forward(app.http.get(format!("{}/v1/models", app.origin)), None).await
}

async fn chat(State(app): State<App>, body: Bytes) -> Response {
    let Ok(slot) = app.slot.try_acquire_owned() else {
        let mut response = error(StatusCode::TOO_MANY_REQUESTS, "EXO busy; no request queued");
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, "3".parse().unwrap());
        return response;
    };
    let processed = tokio::task::spawn_blocking(move || {
        let Ok(mut input) = serde_json::from_slice::<Value>(&body) else {
            return Ok(None);
        };
        if !input["model"].is_string() || !input["messages"].is_array() {
            return Ok(None);
        }
        // A panic leaves only whole entries behind, so a poisoned cache is usable.
        let mut cache = app.cache.lock().unwrap_or_else(PoisonError::into_inner);
        policy::prepare(&mut input, &app.tokenizer, &mut cache).map(|()| Some(input))
    })
    .await;
    let failed = "Gateway could not prepare the request; see the gateway log";
    let input = match processed {
        Ok(Ok(Some(input))) => input,
        Ok(Ok(None)) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid JSON, or model or messages missing",
            )
        }
        Ok(Err(e)) => {
            log(failed, &*e);
            return error(StatusCode::INTERNAL_SERVER_ERROR, failed);
        }
        // The panic hook has already logged where.
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, failed),
    };
    // Do not forward client credentials, cookies, arbitrary paths or host headers.
    forward(
        app.http
            .post(format!("{}/v1/chat/completions", app.origin))
            .json(&input),
        Some(slot),
    )
    .await
}

fn setting(name: &str) -> Result<String, String> {
    env::var(name).map_err(|e| format!("{name}: {e}"))
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    // The default hook prints the panic message, which can quote request text.
    std::panic::set_hook(Box::new(|info| {
        if let Some(at) = info.location() {
            eprintln!("Gateway panicked at {at}");
        }
    }));
    let upstream = reqwest::Url::parse(&setting("EXO_ORIGIN")?)?;
    if upstream.scheme() != "http"
        || upstream.host_str().is_none()
        || !upstream.username().is_empty()
        || upstream.password().is_some()
        || upstream.path() != "/"
        || upstream.query().is_some()
        || upstream.fragment().is_some()
    {
        return Err("Set EXO_ORIGIN to a private HTTP origin without /v1 or credentials".into());
    }
    let path = setting("TOKENIZER_PATH")?;
    let tokenizer =
        Tokenizer::from_file(&path).map_err(|e| format!("Cannot load tokenizer {path}: {e}"))?;
    let state = App {
        origin: upstream.origin().ascii_serialization(),
        http: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(Duration::from_secs(300))
            .build()?,
        slot: Arc::new(Semaphore::new(1)),
        tokenizer: Arc::new(tokenizer),
        cache: Arc::default(),
    };
    let app = Router::new()
        .route("/healthz", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(state);
    let listener =
        tokio::net::TcpListener::bind(env::var("BIND").unwrap_or_else(|_| "127.0.0.1:8787".into()))
            .await?;
    eprintln!("Nemotron-agent listening on {}", listener.local_addr()?);
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream::{pending, repeat_with};

    #[tokio::test(start_paused = true)]
    async fn a_client_that_stops_reading_releases_the_slot() {
        let slot = Arc::new(Semaphore::new(1));
        let permit = slot.clone().try_acquire_owned().ok();
        let body = relay(repeat_with(|| Ok(Bytes::from_static(b"x"))), permit);
        tokio::time::sleep(CLIENT_STALL / 2).await;
        assert_eq!(slot.available_permits(), 0);
        tokio::time::sleep(CLIENT_STALL).await;
        assert_eq!(slot.available_permits(), 1);
        // The unread rest must end in an error, not look like a finished reply.
        assert!(axum::body::to_bytes(body, usize::MAX).await.is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn a_client_that_leaves_before_the_first_byte_releases_the_slot() {
        let slot = Arc::new(Semaphore::new(1));
        let permit = slot.clone().try_acquire_owned().ok();
        drop(relay(pending(), permit));
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(slot.available_permits(), 1);
    }
}
