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
    Json, Router,
};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::{
    env,
    error::Error,
    iter::successors,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokenizers::Tokenizer;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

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
    let mut stream = res.bytes_stream();
    // Dropping the downstream body cancels the upstream read and releases the
    // slot, including if the client leaves before receiving the first byte.
    let body = async_stream::stream! {
        let _slot = permit;
        while let Some(chunk) = stream.next().await {
            // The status is already sent, so only the log can name this cause.
            yield chunk.map_err(|e| {
                let e = e.without_url();
                log("EXO reply was cut off", &e);
                e
            });
        }
    };
    let mut out = (status, Body::from_stream(body)).into_response();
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

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    // The default hook prints the panic message, which can quote request text.
    std::panic::set_hook(Box::new(|info| {
        if let Some(at) = info.location() {
            eprintln!("Gateway panicked at {at}");
        }
    }));
    let upstream = reqwest::Url::parse(&env::var("EXO_ORIGIN")?)?;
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
    let tokenizer = Tokenizer::from_file(env::var("TOKENIZER_PATH")?)?;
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
