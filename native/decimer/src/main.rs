//! Single-job helper. The parent supplies the exact byte count, then keeps
//! stdin open as a cancellation channel. Only NDJSON goes back to the UI.
mod api;
mod input;

use serde::Serialize;
use serde_json::json;
use std::env;
use std::io::{self, Read, Write};
use std::process::ExitCode;
use tokio::sync::oneshot;

type Result<T> = std::result::Result<T, String>;

fn emit(value: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value).map_err(|e| e.to_string())?;
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .map_err(|e| e.to_string())
}

fn progress(stage: &str, count: usize) -> Result<()> {
    emit(&json!({"type":"progress", "stage":stage, "count":count}))
}

async fn recognize(length: &str, expected: &str) -> Result<()> {
    let endpoint = input::endpoint()?;
    if endpoint != expected {
        return Err("DECIMER destination changed. Confirm the new address.".into());
    }
    let size = length
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=100 * 1024 * 1024).contains(n))
        .ok_or("Expected a nonempty file of at most 100 MiB.")?;
    let mut bytes = vec![0; size];
    io::stdin()
        .read_exact(&mut bytes)
        .map_err(|_| "Incomplete upload.")?;
    let format = input::format(&bytes).ok_or("Expected PDF, PNG, JPEG, WebP or HEIC data.")?;

    // A blocking stdin read on Tokio's worker pool would prevent runtime
    // shutdown until the parent closed its pipe, deadlocking normal completion.
    let (tx, cancel) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = io::stdin().read(&mut [0]);
        let _ = tx.send(());
    });
    let result = api::run(&endpoint, bytes, format, cancel).await?;
    emit(&result)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let result = match args.as_slice() {
        [cmd] if cmd == "status" => {
            input::endpoint().and_then(|url| emit(&json!({"endpoint":url})))
        }
        [cmd, length, expected] if cmd == "recognize" => match recognize(length, expected).await {
            Ok(()) => Ok(()),
            Err(message) => emit(&json!({"type":"error", "message":message})),
        },
        _ => Err("Expected status or recognize <bytes> <confirmed-origin>.".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
