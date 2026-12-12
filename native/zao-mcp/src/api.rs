//! HTTP transport shared only by the fixed Workbench routes.
use crate::Reply;
use reqwest::{Client, RequestBuilder, Url, redirect::Policy};
use rmcp::model::CallToolResult;
use serde_json::Value;
use std::{sync::Arc, time::Duration};
use tokio::sync::Semaphore;

const MAX_HTTP_BYTES: usize = 4 * 1024 * 1024;
const MAX_TOOL_BYTES: usize = 128 * 1024;

#[derive(Clone)]
pub struct Api {
    pub port: u16,
    client: Client,
    slots: Arc<Semaphore>,
}

impl Api {
    pub fn new(port: u16) -> Result<Self, reqwest::Error> {
        let client = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self {
            port,
            client,
            slots: Arc::new(Semaphore::new(2)),
        })
    }

    pub fn url(&self, route: &str) -> Url {
        Url::parse(&format!("http://127.0.0.1:{}/api/{route}", self.port))
            .expect("fixed HTTP origin")
    }

    pub async fn read_url(&self, url: Url) -> Result<Value, String> {
        self.send(self.client.get(url)).await
    }

    pub async fn get(&self, route: &str) -> Result<Value, String> {
        self.read_url(self.url(route)).await
    }

    pub async fn post(&self, route: &str, payload: Value) -> Reply {
        let data = self
            .send(self.client.post(self.url(route)).json(&payload))
            .await?;
        compact(data)
    }

    async fn send(&self, request: RequestBuilder) -> Result<Value, String> {
        let _permit = self
            .slots
            .try_acquire()
            .map_err(|_| "Two Workbench requests are already running. Try again later.")?;
        let mut response = request.send().await.map_err(|error| {
            if error.is_timeout() {
                "Workbench timed out. Check the job queue before resubmitting."
            } else {
                "Cannot reach local ZAO Workbench. Check the server and ZAO_MCP_PORT."
            }
        })?;
        let status = response.status();
        if !status.is_success() {
            let help = match status.as_u16() {
                400 | 413 | 415 | 422 => "Check arguments, chemistry and size limits.",
                404 => "Check the Workbench version or job ID.",
                429 => "The queue is full. Retry later.",
                300..=399 => "Redirect refused.",
                _ => "Inspect the local Workbench log.",
            };
            return Err(format!("Workbench HTTP {}. {help}", status.as_u16()));
        }
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Workbench response interrupted.")?
        {
            if chunk.len() > MAX_HTTP_BYTES - body.len() {
                return Err("Workbench response too large. Request fewer molecules.".into());
            }
            body.extend_from_slice(&chunk);
        }
        let mut data: Value =
            serde_json::from_slice(&body).map_err(|_| "Expected Workbench JSON.")?;
        if !data.is_object() {
            return Err("Unexpected Workbench response.".into());
        }
        trim(&mut data);
        Ok(data)
    }
}

// Cap the final selection, after pagination or reduction to a job summary.
pub fn compact(data: Value) -> Reply {
    if data.to_string().len() > MAX_TOOL_BYTES {
        return Err("Tool output too large. Request a smaller batch or page.".into());
    }
    Ok(CallToolResult::structured(data))
}

// SVG, logs and paths may be bulky or private. Summaries are enough for agents.
fn trim(data: &mut Value) {
    match data {
        Value::Object(map) => {
            for key in [
                "svg",
                "query_svg",
                "molblock",
                "logs",
                "outputs_dir",
                "pca",
                "cosine",
                "preview",
            ] {
                map.remove(key);
            }
            for v in map.values_mut() {
                trim(v);
            }
        }
        Value::Array(array) => array.iter_mut().for_each(trim),
        _ => {}
    }
}
